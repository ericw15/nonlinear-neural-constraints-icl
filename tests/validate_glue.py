"""Minimal validation of analysis/glue_metrics.py (paper checks: Def. 1 / M3.2, Fig. S3, Fig. S6). CPU node:
    python -m tests.validate_glue [--real_dirs DIR:AXIS ...]
1. GLUE capacity vs simulated capacity alpha_sim = P / N*, N* = smallest projection dimension with
   P(linearly separable) >= 0.5 (homogeneous classifier, same centred points as GLUE); also the repo's old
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
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    g = lambda X, **kw: glue_analysis(X, device="cpu", **kw)

    print("1. capacity: GLUE vs simulated (and old Chung-2018)")
    print(f"   {'case':28s} {'glue':>8s} {'sim':>8s} {'old':>8s}  glue/sim")
    cases = {f"synthetic sep={s} d={d}": clouds(rng, sep=s, d=d) for s, d in [(0.5, 10), (1.0, 10), (2.0, 10), (1.0, 40)]}
    for spec in args.real:
        d, ax = spec.rsplit(":", 1)
        X, n = real_condition(Path(d), ax)
        cases[f"real {ax} n={n} ({Path(d).parts[3]})"] = X
    for name, X in cases.items():
        a, s, o = g(X)["glue_capacity"], simulated_capacity(X), old_capacity(X)
        print(f"   {name:28s} {a:8.4f} {s:8.4f} {o:8.4f}  {a / s:.2f}")

    print("2. Gaussian clouds (radius 0.5): effective dimension vs raw dimension d")
    for d in (2, 5, 10, 20, 40):
        r = g(clouds(rng, d=d))
        print(f"   d={d:3d}  D_glue={r['glue_dimension']:7.2f}  jittered={r['glue_jittered']:.0f}")
    print("   (d=10): effective radius vs raw radius")
    for rad in (0.25, 0.5, 1.0, 2.0):
        r = g(clouds(rng, radius=rad))
        print(f"   radius={rad:4.2f}  R_glue={r['glue_radius']:7.3f}")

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
