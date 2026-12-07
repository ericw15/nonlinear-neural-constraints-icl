"""Compare GLUE geometry across label axes (from stored glue_per_icl_example_* CSVs) and relate it to ICL accuracy.

Writes to OUT_DIR: glue_summary.csv (early vs late values per axis), glue_accuracy_correlations.csv (Table-1 style),
glue_vs_examples.png. Uses record layer 33 (final layer, as in the paper) and labeling layers 8-33 (layer 0 excluded).
Centre alignment is omitted (about -0.95 by construction for 2 classes); centre-axis alignment is disabled.
numpy/pandas/matplotlib only.

Usage: python -m analysis.glue_compare --geom_dir <dir with glue CSVs> --exp_dir <experiment dir with scores_*.npz>
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from scipy.stats import pearsonr

from configs.settings import axis_file_to_display

METRICS = [("glue_capacity", "Capacity", True), ("glue_dimension", "Eff. dimension", False),
           ("glue_radius", "Eff. radius", False), ("glue_axis_align", "Axis alignment", False)]
LAYERS = [8, 16, 24, 33]
RECORD = 33


def load_glue(geom_dir):
    rows = []
    for f in sorted(Path(geom_dir).glob("glue_per_icl_example_*_target*.csv")):
        axis = re.match(r"glue_per_icl_example_(.+)_target(\d+)\.csv", f.name).group(1)
        d = pd.read_csv(f)
        d["axis"] = axis
        rows.append(d)
    d = pd.concat(rows)
    return d[(d.record_layer == RECORD) & d.target_layer.isin(LAYERS)]


def accuracy_table(exp_dir, axes_display):
    """Accuracy vs shown label per (axis, labeling layer, example index), averaged over experiments and flips."""
    with np.load(Path(exp_dir) / "metadata.npz") as m:
        tls = [int(x) for x in m["target_layers"]]
    out = []
    for f in sorted(Path(exp_dir).glob("scores_*.npz")):
        disp = axis_file_to_display(f.stem.removeprefix("scores_"))
        if disp not in axes_display:
            continue
        with np.load(f) as z:
            acc = (z["all_example_est_probs"].argmax(-1) == z["label_scores"]).mean(axis=(0, 1))  # (L, N)
        for i, tl in enumerate(tls):
            if tl in LAYERS:
                out.append(pd.DataFrame({"axis": disp, "target_layer": tl, "n_examples": np.arange(acc.shape[1]),
                                         "accuracy": acc[i]}))
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom_dir", type=Path, required=True)
    ap.add_argument("--exp_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=None)
    args = ap.parse_args()
    out = args.out_dir or args.geom_dir
    g = load_glue(args.geom_dir)
    def order(a):
        m = re.match(r"^PC(\d+)$", a)
        return (0, -1) if a == "LR" else (0, int(m.group(1))) if m else (1, a)
    axes = sorted(g.axis.unique(), key=order)

    # 1. early vs late, mean over labeling layers
    mean = g.groupby(["axis", "n_examples"])[[m for m, _, _ in METRICS]].mean().reset_index()
    early, late = mean[mean.n_examples <= 20].groupby("axis").mean(), mean[mean.n_examples >= 400].groupby("axis").mean()
    acc = accuracy_table(args.exp_dir, set(axes))
    acc_late = acc[acc.n_examples >= 400].groupby("axis").accuracy.mean()
    summ = pd.DataFrame({"acc_last100": acc_late})
    for m, name, _ in METRICS:
        summ[f"{m}_early"], summ[f"{m}_late"] = early[m], late[m]
    summ = summ.loc[axes]
    summ.round(4).to_csv(out / "glue_summary.csv")
    print(summ.round(3).to_string())

    # 2. Table-1 style correlation across (axis, labeling layer, n_examples)
    mrg = g.merge(acc, on=["axis", "target_layer", "n_examples"])
    corr = []
    for subset, sel in [("all axes", mrg), ("LR+PC only", mrg[mrg.axis.str.match(r"^(LR|PC\d+)$")]),
                        ("rule axes only", mrg[~mrg.axis.str.match(r"^(LR|PC\d+)$")])]:
        for m, _, _ in METRICS:
            ok = sel[[m, "accuracy"]].dropna()
            r, p = pearsonr(ok[m], ok.accuracy)
            corr.append({"subset": subset, "metric": m, "r": r, "p": p, "n": len(ok)})
    corr = pd.DataFrame(corr)
    corr.to_csv(out / "glue_accuracy_correlations.csv", index=False)
    print()
    print(corr.pivot(index="metric", columns="subset", values="r").round(2).to_string())

    # 3. Fig. 4 analogue
    cmap = plt.get_cmap("viridis_r")
    base = [a for a in axes if re.match(r"^(LR|PC\d+)$", a)]
    rules = [a for a in axes if a not in base]
    col = {a: ("red" if a == "LR" else cmap(i / max(len(base) - 2, 1))) for i, a in enumerate([b for b in base if b != "LR"])}
    col["LR"] = "red"
    rule_cols = plt.get_cmap("tab10")
    col.update({a: rule_cols(i) for i, a in enumerate(rules)})
    fig, axs = plt.subplots(1, len(METRICS), figsize=(14, 3.2), dpi=150, constrained_layout=True)
    for ax, (m, name, log) in zip(axs, METRICS):
        for a in axes:
            s = mean[mean.axis == a].sort_values("n_examples")
            ax.plot(s.n_examples, uniform_filter1d(s[m].values, 9), color=col[a], lw=1.6 if a in rules else 1.0,
                    ls="--" if a in rules else "-", label=a)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("# examples (9-pt smooth)")
        if log:
            ax.set_yscale("log")
    axs[-1].legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(f"GLUE geometry, record layer {RECORD}, mean over labeling layers {LAYERS}. "
                 "Solid = LR/PC (linear), dashed = rule axes. Saved every example to 200, then every 10",
                 fontsize=9)
    plt.savefig(out / "glue_vs_examples.png")
    print(f"\nwrote {out}/glue_summary.csv, glue_accuracy_correlations.csv, glue_vs_examples.png")


if __name__ == "__main__":
    main()
