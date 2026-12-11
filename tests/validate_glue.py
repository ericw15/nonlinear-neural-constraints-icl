"""Minimal validation of analysis/glue_metrics.py (paper checks: Def. 1 / M3.2, Fig. S3, Fig. S6). CPU node:
    python -m tests.validate_glue [--real_dirs DIR:AXIS ...]
1. GLUE capacity vs simulated capacity alpha_sim = P / N*, N* = smallest projection dimension with
   P(linearly separable) >= 0.5 (homogeneous classifier, same centered points as GLUE); also the repo's old
   Chung-2018 capacity (compute_manifold_geometry) for comparison.
2. Gaussian clouds: effective dimension should rise with raw dimension, effective radius with raw radius.
3. Real conditions: GLUE capacity vs label-shuffled nulls.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog

from analysis.glue_metrics import glue_analysis

P_SEP = 0.5


def separable(X, y):
    """Is there theta with y_i <theta, x_i> >= 1 for all i? (LP feasibility)"""
    r = linprog(np.zeros(X.shape[1]), A_ub=-(y[:, None] * X), b_ub=-np.ones(len(y)),
                bounds=[(None, None)] * X.shape[1], method="highs")
    return r.status == 0


def simulated_capacity(manifolds, n_rep=20, seed=0):
    X = np.concatenate(manifolds)
    X = X - X.mean(0)
    y = np.concatenate([np.full(len(m), 1.0 if i == 0 else -1.0) for i, m in enumerate(manifolds)])
    rng = np.random.default_rng(seed)
    p = lambda n: np.mean([separable(X @ rng.standard_normal((X.shape[1], n)), y) for _ in range(n_rep)])
    lo, hi = 1, X.shape[1]
    if p(hi) < P_SEP:
        return float("nan")                                     # not separable even in full dimension
    while lo < hi:                                              # smallest n with p(n) >= 0.5
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if p(mid) >= P_SEP else (mid + 1, hi)
    return len(manifolds) / lo


def old_capacity(manifolds):
    from analysis.geometry import compute_manifold_geometry
    a, b = (torch.as_tensor(m, dtype=torch.float32) for m in manifolds)
    return float(compute_manifold_geometry(a, b)["capacity_combined"])


def clouds(rng, N=200, M=50, d=10, sep=1.0, radius=0.5):
    basis = np.linalg.qr(rng.standard_normal((N, d + 1)))[0]
    return [s * sep / 2 * basis[:, 0] + radius * rng.standard_normal((M, d)) @ basis[:, 1:].T / np.sqrt(d)
            for s in (1, -1)]


def fullrank_clouds(rng, N=600, M=50, k=10, radius=0.5, sep=1.0, n_weak=60, weak=0.1):
    """Two clouds: variance mostly in k dims (std radius/sqrt(k)) plus weak isotropic noise in n_weak dims, so each
    class's points are linearly independent (k + n_weak >= M) without jitter."""
    out = []
    for s in (1, -1):
        B = np.linalg.qr(rng.standard_normal((N, 1 + k + n_weak)))[0]
        strong = radius / np.sqrt(k) * rng.standard_normal((M, k)) @ B[:, 1:1 + k].T
        noise = weak * radius / np.sqrt(n_weak) * rng.standard_normal((M, n_weak)) @ B[:, 1 + k:].T
        out.append(s * sep / 2 * B[:, 0] + strong + noise)
    return out


def paper_s6_clouds(rng, R, D, N=1000, P=2, M=200):
    """Paper Suppl. S2.2, uncorrelated case: independent random centers and D axes (iid N(0, 1/N) coordinates, so
    norms ~1), points = u0 + R * sum_i u_i b_i with b uniform on the unit sphere in R^D. The pseudocode does not say
    where R enters; scaling the axes by R makes the raw radius / center norm equal R."""
    out = []
    for _ in range(P):
        u0, U = rng.standard_normal(N) / np.sqrt(N), rng.standard_normal((D, N)) / np.sqrt(N)
        b = rng.standard_normal((M, D))
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        out.append(u0 + R * b @ U)
    return out


def paper_corr_clouds(rng, rho_c, rho_a, R=1.0, D=4, N=1000, M=200):
    """Paper Suppl. S2.2, 2 manifolds: centers and each axis pair mixed by sqrt([[1, rho^2], [rho^2, 1]]), psi=0.
    Returns the clouds and the generated (raw) center and mean axis cosines."""
    A = lambda r: np.real(__import__("scipy.linalg", fromlist=["sqrtm"]).sqrtm(np.array([[1, r * r], [r * r, 1]])))
    cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    u0 = A(rho_c) @ (rng.standard_normal((2, N)) / np.sqrt(N))                     # (2, N) centers
    U = np.stack([A(rho_a) @ (rng.standard_normal((2, N)) / np.sqrt(N)) for _ in range(D)], axis=1)  # (2, D, N)
    out = []
    for mu in range(2):
        b = rng.standard_normal((M, D))
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        out.append(u0[mu] + R * b @ U[mu])
    return out, cos(u0[0], u0[1]), np.mean([cos(U[0, i], U[1, i]) for i in range(D)])


def raw_geometry(X):
    """Participation ratio and PCA radius / center norm (after global centering), averaged over classes."""
    mu = np.concatenate(X).mean(0)
    D, R = [], []
    for m in X:
        m = m - mu
        lam = np.linalg.svd(m - m.mean(0), compute_uv=False) ** 2 / len(m)
        D.append(lam.sum() ** 2 / (lam ** 2).sum())
        R.append(np.sqrt(lam.sum()) / np.linalg.norm(m.mean(0)))
    return np.mean(D), np.mean(R)


def real_condition(exp_dir, axis, target=33, record=33, pos=228):
    from utils import ExperimentStore
    st = ExperimentStore(exp_dir)
    h = st.hiddens(axis)[:, :, st.layer_to_idx[target], pos, list(st.record_layers).index(record)].float().numpy()
    lab = st.scores(axis)["label_scores"][:, :, st.layer_to_idx[target]][:, :, st.save_indices[pos]]
    h, lab = h.reshape(-1, h.shape[-1]), lab.reshape(-1)
    return [h[lab == 0], h[lab == 1]], int(st.save_indices[pos])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="*", default=[], help="EXP_DIR:AXIS pairs")
    ap.add_argument("--parts", nargs="+", choices=["capacity", "clouds", "s6", "corr", "real"], default=["capacity", "clouds", "s6", "corr", "real"])
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    g = lambda X, **kw: glue_analysis(X, device="cpu", **kw)

    if "capacity" in args.parts:
        capacity_check(args, rng, g)
    cases = real_cases(args)
    clouds_and_rest(args, rng, g, cases)


def real_cases(args):
    cases = {}
    for spec in args.real:
        d, ax = spec.rsplit(":", 1)
        X, n = real_condition(Path(d), ax)
        cases[f"real {ax} n={n} ({Path(d).parts[3]})"] = X
    return cases


def capacity_check(args, rng, g):
    print("1. capacity: GLUE vs simulated (and old Chung-2018)")
    print(f"   {'case':28s} {'glue':>8s} {'sim':>8s} {'old':>8s}  glue/sim")
    cases = {f"synthetic sep={s} d={d}": clouds(rng, sep=s, d=d) for s, d in [(0.5, 10), (1.0, 10), (2.0, 10), (1.0, 40)]}
    cases.update(real_cases(args))
    for name, X in cases.items():
        a, s, o = g(X)["glue_capacity"], simulated_capacity(X), old_capacity(X)
        print(f"   {name:28s} {a:8.4f} {s:8.4f} {o:8.4f}  {a / s:.2f}")


def clouds_and_rest(args, rng, g, cases):

    if "clouds" in args.parts:
        print("2. full-rank Gaussian clouds (k strong dims + weak noise in 60 dims; N=600, 50 pts/class, sep=1)")
        print("   raw D = participation ratio, raw R = PCA radius / center norm (paper M2.3), mean over the 2 classes")
        for k, rad in [(2, .5), (5, .5), (10, .5), (20, .5), (40, .5), (10, .25), (10, 1.), (10, 2.)]:
            X = fullrank_clouds(rng, k=k, radius=rad)
            r, raw = g(X), raw_geometry(X)
            print(f"   k={k:3d} radius={rad:4.2f}  D_glue={r['glue_dimension']:6.2f} raw_D={raw[0]:6.2f}   "
                  f"R_glue={r['glue_radius']:6.3f} raw_R={raw[1]:6.3f}  jittered={r['glue_jittered']:.0f}")
    if "s6" in args.parts:
        print("2b. paper Fig. S6 setup (N=1000, P=2, M=200, points on a D-sphere of radius R), 5 reps, mean (sd)")
        print("    c=centering on global mean (paper: none), s=signed anchors for the center/axis split (literal S1.4)")
        for R in (0.3, 0.6, 1.0, 2.0):
            for D in (2, 5, 10):
                row = f"    R={R:3.1f} D={D:2d}"
                for center, signed in ((False, True), (False, False), (True, False)):
                    v = np.array([[q["glue_radius"], q["glue_dimension"], q["glue_jittered"]]
                                  for q in (g(paper_s6_clouds(np.random.default_rng(100 * k), R, D), center=center,
                                              signed=signed, seed=k) for k in range(5))])
                    row += (f" | c={str(center)[0]} s={str(signed)[0]}: R={v[:, 0].mean():5.2f} ({v[:, 0].std():.2f})"
                            f" D={v[:, 1].mean():5.2f}")
                print(row + f" | jittered={v[:, 2].mean():.0f}")
    if "corr" in args.parts:
        print("2c. paper correlated clouds (N=1000, P=2, M=200, R=1, D=4), 3 reps, mean; no centering unless noted")
        for rc, ra, center in [(0, 0, False), (.4, 0, False), (.8, 0, False), (0, .4, False), (0, .8, False),
                               (.8, 0, True)]:
            rows = []
            for k in range(3):
                X, c_raw, a_raw = paper_corr_clouds(np.random.default_rng(10 + k), rc, ra)
                q = g(X, center=center, seed=k)
                rows.append([c_raw, a_raw, q["glue_center_align"], q["glue_axis_align"], q["glue_center_axis_align"],
                             q["glue_capacity"]])
            m = np.mean(rows, axis=0)
            print(f"    rho_c={rc:.1f} rho_a={ra:.1f}{' centered' if center else '        '}  raw: center cos={m[0]:5.2f}"
                  f" axis cos={m[1]:5.2f} | glue: center={m[2]:5.2f} axis={m[3]:5.2f} center-axis={m[4]:5.2f}"
                  f" capacity={m[5]:.3f}")
    if "real" not in args.parts:
        return
    print("3. real conditions: GLUE capacity vs 5 label shuffles")
    for name, X in cases.items():
        if not name.startswith("real"):
            continue
        allx, sizes = np.concatenate(X), [len(X[0]), len(X[1])]
        null = []
        for k in range(5):
            p = np.random.default_rng(k).permutation(len(allx))
            null.append(g([allx[p[:sizes[0]]], allx[p[sizes[0]:]]])["glue_capacity"])
        print(f"   {name:28s} actual={g(X)['glue_capacity']:.4f}  shuffled={np.mean(null):.4f} ± {np.std(null):.4f}")


if __name__ == "__main__":
    main()
