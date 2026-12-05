"""Real-data check for analysis/glue_metrics.py: GPU (pgd) vs exact (nnls) GLUE at a few ICL positions, with timing.
Read-only on the experiment dir. Run on a GPU node:
    python -m tests.check_glue_real_data --exp_dir <experiment dir> --axis xor_pc1_pc2 [--target 33 --record 33]
"""
import argparse
import time
from pathlib import Path

import numpy as np

from analysis.glue_metrics import glue_analysis
from utils import ExperimentStore

MAIN = ["glue_capacity", "glue_dimension", "glue_radius", "glue_utility"]

ap = argparse.ArgumentParser()
ap.add_argument("--exp_dir", type=Path, required=True)
ap.add_argument("--axis", required=True)
ap.add_argument("--target", type=int, default=33)
ap.add_argument("--record", type=int, default=33)
ap.add_argument("--positions", type=int, nargs="+", default=[1, 100, 228])
args = ap.parse_args()

store = ExperimentStore(args.exp_dir)
tl_idx, rl_idx = store.layer_to_idx[args.target], list(store.record_layers).index(args.record)
h = store.hiddens(args.axis)[:, :, tl_idx, :, rl_idx].float().numpy()     # (n_exp, 2, n_saved, D)
lab = store.scores(args.axis)["label_scores"][:, :, tl_idx][:, :, store.save_indices]
h, lab = h.reshape(-1, *h.shape[2:]), lab.reshape(-1, lab.shape[-1])
for pos in args.positions:
    m = lab[:, pos] == 0
    X = [h[m, pos], h[~m, pos]]
    res = {}
    for solver in ("pgd", "nnls"):
        t0 = time.time()
        res[solver] = glue_analysis(X, solver=solver, seed=pos)
        res[solver]["sec"] = time.time() - t0
    a, b = res["nnls"], res["pgd"]
    print(f"n_examples={store.save_indices[pos]} classes={m.sum()}/{(~m).sum()} D={h.shape[-1]} "
          f"jittered={b['glue_jittered']:.0f} independent={b['glue_independent']:.0f} viol={b['glue_max_violation']:.1e}")
    for k in MAIN + ["glue_center_align", "glue_axis_align"]:
        print(f"   {k:22s} nnls={a[k]:.6g} pgd={b[k]:.6g} rel.diff={abs(a[k] - b[k]) / max(abs(a[k]), 1e-12):.1e}")
    print(f"   time: pgd {b['sec']:.2f}s  nnls {a['sec']:.2f}s")
