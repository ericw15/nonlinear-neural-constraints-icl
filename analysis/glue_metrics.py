"""GLUE manifold capacity and effective geometry, implemented from the paper (the authors' code is not public).

Source: Chou et al., "Geometry Linked to Untangling Efficiency Reveals Structure and Computation in Neural
Populations", bioRxiv 10.1101/2024.02.26.582157 v2 (Methods M3, Algorithm 1, Suppl. S1).

For each of n_t draws of a Gaussian vector t and a dichotomy y (one-vs-rest by default):
    min_v ||v - t||^2  s.t.  y_mu * <v, x> <= 0  for every point x of every manifold mu
Its dual is a non-negative least squares problem, min_{lam>=0} ||G^T lam - t||, with rows G_i = y_mu * x_i.
Anchor point of manifold mu: s_mu = sum_i lam_i G_i / sum_i lam_i (0 if the manifold has no support).
With S (P x r) the anchors, S0 their mean over draws (centers), S1 = S - S0 (axis parts):
    a = (St)'(SS')^+(St),  b = (S1 t)'(S1 S1')^+(S1 t),  c = (S1 t)'(S0 S0' + S1 S1')^+(S1 t)
    capacity  = P / E[a]                 dimension D = E[b] / P
    radius  R = sqrt(E[c] / (E[b]-E[c])) utility   Psi = E[c] / E[a]
    exact identity: capacity = Psi * (1 + R^-2) / D
plus summary statistics: anchor center norm, anchor radius ||s1||_rms / ||s0||, and center, axis and center-axis
alignment (mean pairwise cosine over manifolds mu != nu).

Choices (see docs/GLUE_PLAN.md):
  * Center/axis parts are taken from the unsigned support points (signed=True gives the literal S1.4 reading).
  * Axis alignment is a sign-free subspace overlap of the manifolds' anchor axis parts (our construction): the
    paper's mean per-draw cosine cancels because the axis parts' relative sign flips between draws.
    Center-axis alignment is disabled (always NaN, column kept): the paper's per-draw cosine has the same sign
    problem, was never tested with nonzero center-axis correlation, and is not used in the paper's results.
  * Radius and utility use the M3.3/S1 forms; Algorithm 1 prints different ones (1 - E[c]/E[a], and E[a]-E[c] in R's
    denominator) that break the capacity identity. Alignments are cosines, as in Algorithm 1.
  * Points are centered on the global mean of all points first (repo-wide convention; GLUE is not translation-invariant).
  * If a manifold's points are linearly dependent, its anchor is not unique (only capacity is); as in the paper (M3.1),
    tiny Gaussian noise (1e-6 x RMS norm) is added when N >= total points, flagged in glue_jittered; glue_independent=0
    marks results whose anchors are still not unique (N < total points). Jittered problems are ill-conditioned, so
    they are always solved with exact NNLS.
  * The problem is solved exactly in the span of the points (r <= total points): t's component outside the span
    changes neither the optimum nor S t.
  * solver="nnls" (default): scipy NNLS per draw, exact. On real data (200 points, N=2560) it took ~0.8 s per
    condition vs ~1.1 s for "pgd", which also failed to converge at the first ICL position.
    solver="pgd": batched FISTA on the dual (reuses manifold_analysis._solve_dual_nesterov) plus an exact re-solve on
    the found support; kept for larger problems.
  * With 2 classes and global centering the class centers are nearly opposite, so glue_center_align is close to -1
    by construction; it is informative only for P > 2.

Input convention matches compute_manifold_geometry: each manifold is (n_points, n_features).
"""
import numpy as np
import torch

from analysis.manifold_analysis import _prepare_dual_solver, _resolve_device, _solve_dual_nesterov

GLUE_KEYS = ["glue_capacity", "glue_dimension", "glue_radius", "glue_utility", "glue_center_norm",
             "glue_anchor_radius", "glue_center_align", "glue_axis_align", "glue_center_axis_align",
             "glue_max_violation", "glue_jittered", "glue_independent"]


def center_on_global_mean(manifolds):
    """Subtract the mean of all points (pooled over manifolds) from every manifold."""
    mu = torch.cat(manifolds, dim=0).mean(dim=0, keepdim=True)
    return [m - mu for m in manifolds]


def one_vs_rest(P):
    """(P, P) dichotomies: row mu labels manifold mu +1 and the rest -1."""
    return 2 * np.eye(P, dtype=np.int64) - 1


def _span_coordinates(manifolds, rtol=1e-10):
    """Isometric coordinates of all points in their span: list of (M_mu, r) tensors."""
    X = torch.cat(manifolds, dim=0)                              # (M_tot, N)
    U, S, _ = torch.linalg.svd(X, full_matrices=False)          # X = U S V'
    keep = S > rtol * S.max()
    Z = U[:, keep] * S[keep]                                     # (M_tot, r): same inner products as X
    return list(torch.split(Z, [m.shape[0] for m in manifolds]))


def _solve_duals(G, T, solver, max_iter):
    """lam >= 0 minimising ||G' lam - t|| for each column t of T. G: (m, r), T: (r, k) -> (m, k)."""
    if solver == "nnls":
        from scipy.optimize import nnls
        A = G.T.cpu().numpy()
        lam = np.stack([nnls(A, t, maxiter=50 * A.shape[1])[0] for t in T.T.cpu().numpy()], axis=1)
        return torch.as_tensor(lam, device=G.device, dtype=G.dtype)
    if solver == "pgd":
        K, L = _prepare_dual_solver(G.T)                         # K = G G'
        lam = _solve_dual_nesterov(K, torch.zeros(G.shape[0], T.shape[1], device=G.device, dtype=G.dtype),
                                   G @ T, 1.0 / L, max_iter)
        return _polish(G, T, lam)
    raise ValueError(f"unknown solver {solver!r}")


def _polish(G, T, lam, rel=1e-8, tol=1e-9):
    """Exact re-solve on PGD's support: least squares on the active rows, kept per draw only if it satisfies the
    NNLS optimality conditions (lam > 0 on the support, dual gradient K lam - G t >= 0 off it)."""
    out = lam.clone()
    for k in range(T.shape[1]):
        a = lam[:, k] > rel * lam[:, k].max().clamp_min(1e-30)
        if not a.any():
            continue
        sol = torch.linalg.lstsq(G[a].T, T[:, k:k + 1]).solution.squeeze(1)
        if (sol <= 0).any():
            continue
        cand = torch.zeros_like(lam[:, k])
        cand[a] = sol
        grad = G @ (G.T @ cand - T[:, k])
        if (grad[~a] >= -tol * T[:, k].norm()).all():
            out[:, k] = cand
    return out


def sample_anchors(Z, T, Y, solver="nnls", max_iter=3000):
    """Anchor points for draws (t_k, y_k). Z: list of P (M_mu, r); T: (n_t, r); Y: (n_t, P) in {+1,-1}.
    Returns S (n_t, P, r), the max relative primal violation max(G v)/||t|| (0 for an exact solve) and
    active (n_t, P): whether manifold mu had support in draw k (its anchor is undefined, set to 0, otherwise)."""
    P, r = len(Z), Z[0].shape[1]
    sizes = [z.shape[0] for z in Z]
    owner = torch.repeat_interleave(torch.arange(P, device=T.device), torch.tensor(sizes, device=T.device))
    Zall = torch.cat(Z, dim=0)                                   # (M_tot, r)
    S = torch.zeros(T.shape[0], P, r, device=T.device, dtype=T.dtype)
    active = torch.zeros(T.shape[0], P, device=T.device, dtype=torch.bool)
    worst = torch.zeros((), device=T.device, dtype=T.dtype)
    for y in torch.unique(Y, dim=0):                             # one batched solve per distinct dichotomy
        idx = torch.nonzero((Y == y).all(dim=1)).squeeze(1)
        G = y[owner].to(T.dtype).unsqueeze(1) * Zall             # rows y_mu * x_i
        lam = _solve_duals(G, T[idx].T, solver, max_iter)        # (M_tot, k)
        v = T[idx].T - G.T @ lam
        worst = torch.maximum(worst, ((G @ v).clamp_min(0).max(dim=0).values
                                      / T[idx].norm(dim=1).clamp_min(1e-12)).max())
        for mu in range(P):
            sel = owner == mu
            w = lam[sel]                                         # (M_mu, k)
            tot = w.sum(dim=0)
            s = (G[sel].T @ w) / tot.clamp_min(1e-30)            # (r, k)
            S[idx, mu] = torch.where(tot > 1e-12, s, torch.zeros_like(s)).T
            active[idx, mu] = tot > 1e-12
    return S, worst, active


def _quad(x, M, rtol=1e-8):
    """Batched x' M^+ x. x: (k, P), M: (k, P, P)."""
    return torch.einsum("kp,kpq,kq->k", x, torch.linalg.pinv(M, rtol=rtol, hermitian=True), x)


def _mean_offdiag_cos(A, B):
    """Mean over mu != nu (and over the leading batch dim) of cos(A[..., mu, :], B[..., nu, :]); zero vectors skipped."""
    An = A / A.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    Bn = B / B.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    C = An @ Bn.transpose(-1, -2)                                # (..., P, P)
    ok = (A.norm(dim=-1, keepdim=True) > 1e-12) & (B.norm(dim=-1, keepdim=True) > 1e-12).transpose(-1, -2)
    ok = ok & ~torch.eye(C.shape[-1], dtype=torch.bool, device=C.device)
    return (C[ok].mean() if ok.any() else C.new_tensor(float("nan")))


def _subspace_overlap(A, B):
    """Sign-free alignment of the subspaces explored by two sets of vectors (rows of A, B):
    sqrt(tr(CA CB) / sqrt(tr CA^2 tr CB^2)), C = second-moment matrix. Equals the RMS principal cosine for isotropic
    spreads; invariant to flipping the sign of any row."""
    num = (A @ B.T).pow(2).sum()
    den = torch.sqrt((A @ A.T).pow(2).sum() * (B @ B.T).pow(2).sum())
    return torch.sqrt(num / den) if den > 0 else A.new_tensor(float("nan"))


def glue_from_anchors(S, T, Y=None, signed=False, active=None):
    """GLUE capacity and geometry from anchors S (n_t, P, r), draws T (n_t, r) and dichotomies Y (n_t, P).

    signed=False (default): split the unsigned support points x_mu = y_mu * s_mu (points on the manifold) into center
    and axis parts. Only capacity is independent of this choice (dimension uses S1 = S - S0).
    signed=True: literal S1.4 (center = mean of the signed anchors). With 2 manifolds and one-vs-rest, the two
    dichotomies are mirror images, so signed centers average to ~0 and the radius blows up (it did not reproduce the
    paper's Fig. S6; see docs/GLUE_PLAN.md)."""
    n_t, P, _ = S.shape
    if not signed and Y is not None:
        S = Y.to(S.dtype).unsqueeze(-1) * S                      # unsigned support points; row signs leave a unchanged
    S0 = S.mean(dim=0)                                           # (P, r) anchor centers
    S1 = S - S0                                                  # (n_t, P, r) axis parts
    St, S1t = torch.einsum("kpr,kr->kp", S, T), torch.einsum("kpr,kr->kp", S1, T)
    G0 = (S0 @ S0.T).expand(n_t, P, P)
    G1 = S1 @ S1.transpose(1, 2)
    Ea = _quad(St, S @ S.transpose(1, 2)).mean()
    Eb = _quad(S1t, G1).mean()
    Ec = _quad(S1t, G0 + G1).mean()
    nan = S.new_tensor(float("nan"))
    c0 = S0.norm(dim=1)                                          # (P,)
    return {
        "glue_capacity": P / Ea if Ea > 0 else nan,
        "glue_dimension": Eb / P,
        "glue_radius": torch.sqrt(Ec / (Eb - Ec)) if Eb > Ec else nan,
        "glue_utility": Ec / Ea if Ea > 0 else nan,
        "glue_center_norm": c0.mean(),
        "glue_anchor_radius": (S1.pow(2).sum(dim=2).mean(dim=0).sqrt() / c0.clamp_min(1e-30)).mean(),
        "glue_center_align": _mean_offdiag_cos(S0, S0),
        "glue_axis_align": _axis_alignment(S1, active),
        "glue_center_axis_align": nan,   # disabled: unvalidated, see module docstring
    }


def _axis_alignment(S1, active=None):
    """Mean over manifold pairs of the subspace overlap of their axis parts (active draws only). Replaces Algorithm
    1's mean per-draw cosine, whose sign flips from draw to draw and cancels (validated: tests/validate_glue.py)."""
    P = S1.shape[1]
    keep = (lambda m: active[:, m]) if active is not None else (lambda m: slice(None))
    vals = [_subspace_overlap(S1[keep(m), m], S1[keep(n), n]) for m in range(P) for n in range(m + 1, P)]
    return torch.stack(vals).nanmean()


@torch.no_grad()
def glue_analysis(manifolds, n_t=200, dichotomies=None, center=True, solver="nnls", max_iter=3000, seed=0,
                  device=None, dtype=torch.float64, T=None, Y=None, jitter=True, signed=False):
    """GLUE metrics for a list of P manifolds, each (n_points, n_features). Returns a dict of floats (GLUE_KEYS).
    jitter: add tiny noise when a manifold's points are linearly dependent (see _make_independent).
    signed: center/axis split on signed anchors (literal S1.4) instead of unsigned support points (see glue_from_anchors).

    dichotomies: (n_y, P) array in {+1,-1}; default one-vs-rest. T (n_t, r) and Y (n_t, P) may be passed to reuse
    the same draws across solvers (r = rank of the centered points; see _span_coordinates)."""
    device = _resolve_device(device)
    X = [torch.as_tensor(m, device=device, dtype=dtype) for m in manifolds]
    if center:
        X = center_on_global_mean(X)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    X, jittered = _make_independent(X, gen) if jitter else (X, False)
    if jittered:
        solver = "nnls"   # jittered points are nearly dependent: ill-conditioned for FISTA, exact NNLS is reliable
    Z = _span_coordinates(X)
    if T is None:
        T = torch.randn(n_t, Z[0].shape[1], generator=gen, dtype=dtype).to(device)
    if Y is None:
        D = torch.as_tensor(one_vs_rest(len(X)) if dichotomies is None else dichotomies)
        Y = D[torch.randint(len(D), (T.shape[0],), generator=gen)]
    Y = torch.as_tensor(Y, device=device)
    S, worst, active = sample_anchors(Z, T.to(device, dtype), Y, solver, max_iter)
    out = glue_from_anchors(S, T.to(device, dtype), Y, signed=signed, active=active)
    out["glue_max_violation"] = worst
    out["glue_jittered"] = float(jittered)
    out["glue_independent"] = float(_independent(X))   # 0: anchors (D, R, Psi, alignments) not unique
    return {k: float(v) for k, v in out.items()}


def _make_independent(X, gen, scale=1e-6):
    """Paper (M3.1): points of a manifold are assumed linearly independent, else anchors (dual weights) are not
    unique; add tiny Gaussian noise if needed and possible (N >= total points). Returns (X, jittered)."""
    N, M_tot = X[0].shape[1], sum(m.shape[0] for m in X)
    if _independent(X) or N < M_tot:
        return X, False
    rms = torch.cat(X).pow(2).sum(dim=1).mean().sqrt()
    noise = [torch.randn(m.shape, generator=gen, dtype=m.dtype).to(m.device) for m in X]
    return [m + scale * rms / N ** 0.5 * e for m, e in zip(X, noise)], True


def _independent(X):
    return all(torch.linalg.matrix_rank(m) == m.shape[0] for m in X)
