"""Checks for analysis/glue_metrics.py. Run on a compute node (torch does not load on the login node):
    python -m tests.test_glue_metrics
"""
import numpy as np
import torch

from analysis.glue_metrics import (glue_analysis, glue_from_anchors, sample_anchors, _span_coordinates, GLUE_KEYS,
                                   _subspace_overlap)
from configs.settings import axis_file_to_display

DEV = "cpu"
MAIN = ["glue_capacity", "glue_dimension", "glue_radius", "glue_utility"]


def clouds(seed=0, n=40, N=120, d=10, sep=1.0, sizes=None):
    """Two Gaussian clouds in a d-dim subspace of R^N, centres sep apart."""
    rng = np.random.default_rng(seed)
    sizes = sizes or (n, n)
    basis = np.linalg.qr(rng.standard_normal((N, d + 1)))[0]
    out = []
    for k, m in enumerate(sizes):
        c = (1 if k == 0 else -1) * sep / 2 * basis[:, 0]             # centres at +-sep/2
        out.append(c + 0.5 * rng.standard_normal((m, d)) @ basis[:, 1:].T)
    return out


def test_identity():
    g = glue_analysis(clouds(), n_t=100, solver="nnls", device=DEV)
    rhs = g["glue_utility"] * (1 + g["glue_radius"] ** -2) / g["glue_dimension"]
    assert abs(rhs / g["glue_capacity"] - 1) < 1e-9, (g, rhs)


def test_pgd_matches_nnls():
    for seed in range(3):
        X = clouds(seed=seed, sep=0.5 + seed, d=50)            # full-rank, well-conditioned: no jitter, PGD path
        a = glue_analysis(X, n_t=100, solver="nnls", device=DEV, seed=seed)
        b = glue_analysis(X, n_t=100, solver="pgd", device=DEV, seed=seed)
        assert b["glue_jittered"] == 0
        for k in MAIN:
            assert abs(a[k] - b[k]) <= 1e-6 * abs(a[k]), (seed, k, a[k], b[k])
        assert b["glue_max_violation"] < 1e-8, b["glue_max_violation"]


def test_span_reduction_exact():
    X = [torch.as_tensor(x, dtype=torch.float64) for x in clouds(N=30, n=8, d=12)]   # independent points
    mu = torch.cat(X).mean(0)
    X = [x - mu for x in X]
    _, _, Vt = torch.linalg.svd(torch.cat(X), full_matrices=False)
    keep = torch.linalg.svdvals(torch.cat(X)) > 1e-10 * torch.linalg.svdvals(torch.cat(X)).max()
    V = Vt[keep].T                                            # (N, r) basis of the span
    T = torch.randn(50, 30, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    Y = torch.tensor([[1, -1], [-1, 1]])[torch.randint(2, (50,), generator=torch.Generator().manual_seed(2))]
    full = glue_from_anchors(sample_anchors(X, T, Y, solver="nnls")[0], T, Y)
    Z = _span_coordinates(X)
    # same draws in span coordinates: Z = X V Q with Q a sign matrix, so t_r = Q V' t
    Q = torch.linalg.lstsq(torch.cat(Z), torch.cat(X) @ V).solution
    Tr = T @ V @ Q
    red = glue_from_anchors(sample_anchors(Z, Tr, Y, solver="nnls")[0], Tr, Y)
    for k in MAIN:
        assert abs(float(full[k]) - float(red[k])) <= 1e-8 * abs(float(full[k])), (k, full[k], red[k])


def test_translation_invariance():
    X = clouds(seed=3)
    a = glue_analysis(X, n_t=60, solver="nnls", device=DEV)
    b = glue_analysis([x + 5.0 for x in X], n_t=60, solver="nnls", device=DEV)
    for k in GLUE_KEYS[:-3]:                                   # skip diagnostics
        if np.isnan(a[k]) and np.isnan(b[k]):                  # disabled metrics
            continue
        assert abs(a[k] - b[k]) <= 1e-6 * max(1, abs(a[k])), (k, a[k], b[k])


def test_sanity():
    near = glue_analysis(clouds(sep=0.2), n_t=100, solver="nnls", device=DEV)
    far = glue_analysis(clouds(sep=4.0), n_t=100, solver="nnls", device=DEV)
    assert far["glue_capacity"] > near["glue_capacity"], (near, far)
    lo = glue_analysis(clouds(d=2, sep=1.0), n_t=100, solver="nnls", device=DEV)
    hi = glue_analysis(clouds(d=20, sep=1.0), n_t=100, solver="nnls", device=DEV)
    assert hi["glue_dimension"] > lo["glue_dimension"], (lo, hi)
    odd = glue_analysis(clouds(sizes=(25, 55)), n_t=60, solver="pgd", device=DEV)   # unequal class sizes
    assert all(np.isfinite(odd[k]) for k in MAIN), odd


def test_independence_flags():
    g = glue_analysis(clouds(), n_t=20, solver="nnls", device=DEV)                 # 40 pts in 11 dims, N=120
    assert g["glue_jittered"] == 1 and g["glue_independent"] == 1, g
    g = glue_analysis(clouds(N=60), n_t=20, solver="nnls", device=DEV)             # 80 pts, N=60: impossible
    assert g["glue_jittered"] == 0 and g["glue_independent"] == 0, g


def test_axis_alignment_sign_invariant():
    g = torch.Generator().manual_seed(0)
    A, B = torch.randn(50, 20, generator=g, dtype=torch.float64), torch.randn(50, 20, generator=g, dtype=torch.float64)
    flip = torch.where(torch.rand(50, 1, generator=g) < 0.5, -1.0, 1.0).to(torch.float64)
    assert abs(float(_subspace_overlap(A, B)) - float(_subspace_overlap(flip * A, B))) < 1e-12
    assert abs(float(_subspace_overlap(A, A)) - 1) < 1e-12


def test_display_names():
    assert axis_file_to_display("xor_pc1_pc2") == "XOR_PC1_PC2"
    assert axis_file_to_display("diag_pc1_pc2_a45") == "DIAG_PC1_PC2_a45"
    assert axis_file_to_display("band_pc2") == "BAND_PC2"
    assert axis_file_to_display("radial_pc1_pc2") == "RADIAL_PC1_PC2"
    assert axis_file_to_display("pcascore_pc8") == "PC8" and axis_file_to_display("lr") == "LR"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
