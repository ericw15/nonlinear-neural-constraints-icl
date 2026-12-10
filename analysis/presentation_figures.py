"""Slide figures (16:9-friendly) for the label-rule experiments: tasks, accuracy, GLUE geometry, correlations.

Reads (read-only) the partner run (scores_*.npz, prep score tables, old-metric correlations) and our stored GLUE CSVs;
writes PNG (200 dpi) + PDF to --out. Colour = task family (reference palette slots 1-3, validated all-pairs in light
mode); tasks within a family are told apart by direct labels and line style. Geometry: record layer 33, mean over
labeling layers 8-33 (layer 0 excluded). numpy/pandas/matplotlib only.

Usage: python -m analysis.presentation_figures --exp_dir <partner exp dir> --prep_dir <partner prep dir>
       --glue_dir <dir with glue CSVs> --glue_corr <glue_accuracy_correlations.csv> --out <dir>
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import uniform_filter1d
from scipy.stats import pearsonr, ttest_rel

from configs.settings import axis_file_to_display

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAM = {"lin": ("Linear: LR, PC1-8, diag", "#257de0"), "trail": ("Linear: PC32-512", "#00b894"),
       "nonlin": ("Nonlinear: band, radial, XOR", "#f47230")}
TASKS = [("lr", "LR", "lin"), ("pcascore_pc1", "PC1", "lin"), ("pcascore_pc2", "PC2", "lin"),
         ("pcascore_pc4", "PC4", "lin"), ("pcascore_pc8", "PC8", "lin"), ("diag_pc1_pc2_a45", "diag 45°", "lin"),
         ("diag_pc1_pc2_a135", "diag 135°", "lin"), ("pcascore_pc32", "PC32", "trail"),
         ("pcascore_pc128", "PC128", "trail"), ("pcascore_pc512", "PC512", "trail"), ("band_pc1", "band PC1", "nonlin"),
         ("band_pc2", "band PC2", "nonlin"), ("radial_pc1_pc2", "radial", "nonlin"), ("xor_pc1_pc2", "XOR", "nonlin")]
LAYERS, RECORD = [8, 16, 24, 33], 33
METRICS = [("glue_capacity", "Capacity"), ("glue_dimension", "Effective dimension"), ("glue_radius", "Effective radius"),
           ("glue_axis_align", "Axis alignment")]
STYLES = ["-", "--", ":", "-.", (0, (5, 1, 1, 1))]


def style():
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "legend.fontsize": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def direct_labels(ax, items, x, span):
    """items: (y, text) at the right end; spread vertically so labels do not collide."""
    items = sorted(items)
    gap, placed = 0.065 * span, []
    for y, t in items:
        y = max(y, placed[-1][0] + gap) if placed else y
        placed.append((y, t))
    for y, t in placed:
        ax.text(x, y, t, fontsize=10, color=INK, va="center")


def load_accuracy(exp_dir):
    with np.load(exp_dir / "metadata.npz") as m:
        tls = [int(v) for v in m["target_layers"]]
    keep = [tls.index(l) for l in LAYERS]
    acc, by_layer = {}, {}
    for f, _, _ in TASKS:
        with np.load(exp_dir / f"scores_{f}.npz") as z:
            c = (z["all_example_est_probs"].argmax(-1) == z["label_scores"]).astype(float).mean(axis=1)  # (E, L, N)
        acc[f] = c[:, keep].mean(axis=1)                                                             # (E, N)
        by_layer[f] = {tl: c[:, i, -100:].mean() for i, tl in enumerate(tls)}
    return acc, by_layer


def load_glue(glue_dir, record=RECORD):
    out = {}
    for f, _, _ in TASKS:
        d = pd.concat([pd.read_csv(glue_dir / f"glue_per_icl_example_{axis_file_to_display(f)}_target{tl}.csv")
                       for tl in LAYERS])
        out[f] = d[d.record_layer == record].groupby("n_examples")[[m for m, _ in METRICS]].mean().reset_index()
    return out


def fig_gallery(prep_dir, out):
    """Where each rule puts its labels in the PC1-PC2 plane (labeling layer 16, all 1200 sentences)."""
    z1 = joblib.load(prep_dir / "hidden_mean_pcascore_pc1_example_scores.pkl")[16].to_numpy()
    z2 = joblib.load(prep_dir / "hidden_mean_pcascore_pc2_example_scores.pkl")[16].to_numpy()
    show = [("pcascore_pc1", "PC1 (linear)"), ("diag_pc1_pc2_a45", "diag 45° (linear)"), ("band_pc1", "band PC1"),
            ("radial_pc1_pc2", "radial"), ("xor_pc1_pc2", "XOR")]
    fig, axs = plt.subplots(1, len(show), figsize=(13.33, 3.0), sharex=True, sharey=True)
    for ax, (f, title) in zip(axs, show):
        y = joblib.load(prep_dir / f"hidden_mean_{f}_example_scores.pkl")[16].to_numpy() >= 0
        for lab, col, name in ((False, FAM["lin"][1], "label 0"), (True, FAM["nonlin"][1], "label 1")):
            ax.scatter(z1[y == lab], z2[y == lab], s=7, color=col, alpha=0.6, linewidths=0, label=name)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(-3, 3), ax.set_ylim(-3, 3)
        ax.set_xlabel("PC1 score")
    axs[0].set_ylabel("PC2 score")
    axs[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, markerscale=2.5)
    fig.suptitle("Label rules in the plane of two principal components (labeling layer 16, 1,200 sentences)",
                 fontsize=13, y=1.04)
    save(fig, out, "01_task_gallery")


def fig_accuracy(acc, out):
    groups = [("LR and leading PCs", ["lr", "pcascore_pc1", "pcascore_pc2", "pcascore_pc4", "pcascore_pc8"]),
              ("Rotated cuts and trailing PCs", ["diag_pc1_pc2_a45", "diag_pc1_pc2_a135", "pcascore_pc32",
                                                 "pcascore_pc128", "pcascore_pc512"]),
              ("Nonlinear rules", ["band_pc1", "band_pc2", "radial_pc1_pc2", "xor_pc1_pc2"])]
    meta = {f: (lab, fam) for f, lab, fam in TASKS}
    fig, axs = plt.subplots(1, 3, figsize=(13.33, 4.2), sharey=True)
    lo, hi = 0.47, 0.78
    for ax, (title, fs) in zip(axs, groups):
        labels = []
        for k, f in enumerate(fs):
            a = acc[f]
            m = uniform_filter1d(a.mean(0), 25)
            se = uniform_filter1d(a.std(0, ddof=1) / np.sqrt(len(a)), 25)
            col = FAM[meta[f][1]][1]
            x = np.arange(len(m))
            ax.plot(x, m, color=col, lw=2, ls=STYLES[k % len(STYLES)])
            ax.fill_between(x, m - se, m + se, color=col, alpha=0.15, lw=0)
            labels.append((m[-1], meta[f][0]))
        direct_labels(ax, labels, 508, hi - lo)
        ax.axhline(0.5, color=INK2, lw=1, ls=(0, (2, 2)))
        ax.set_title(title)
        ax.set_xlim(0, 600)
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.set_xlabel("Number of in-context examples")
    axs[0].set_ylim(lo, hi)
    axs[0].set_ylabel("Accuracy (vs shown label)")
    handles = [plt.Line2D([], [], color=c, lw=3) for _, c in FAM.values()]
    fig.suptitle("ICL accuracy by label rule (labeling layers 8-33, band = ±1 SEM over 100 experiments, "
                 "dashed gray = chance)", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, [n for n, _ in FAM.values()], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, out, "02a_accuracy_curves")

    late = pd.DataFrame([{"task": lab, "fam": fam, "acc": acc[f][:, -100:].mean(),
                          "se": acc[f][:, -100:].mean(1).std(ddof=1) / np.sqrt(len(acc[f]))} for f, lab, fam in TASKS])
    late = late.sort_values("acc")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.axvline(0.5, color=INK2, lw=1, ls=(0, (2, 2)))
    for i, r in enumerate(late.itertuples()):
        ax.errorbar(r.acc, i, xerr=r.se, fmt="o", ms=8, color=FAM[r.fam][1], ecolor=FAM[r.fam][1], capsize=0)
        ax.text(r.acc + 0.006, i, f"{r.acc:.3f}", va="center", fontsize=10, color=INK2)
    ax.set_yticks(range(len(late)), late.task)
    ax.set_xlim(0.48, 0.76)
    ax.set_xlabel("Accuracy, last 100 examples (layers 8-33, SEM ≈ 0.002, smaller than the markers)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], color=c, marker="o", ls="", ms=8) for _, c in FAM.values()]
    ax.legend(handles, [n for n, _ in FAM.values()], loc="lower right", frameon=False)
    ax.set_title("Accuracy per task, last 100 examples")
    save(fig, out, "02b_accuracy_summary")
    return late.set_index("task")


def fig_geometry(glue, out):
    fig, axs = plt.subplots(1, 4, figsize=(13.33, 3.9))
    for ax, (m, name) in zip(axs, METRICS):
        for fam, (fname, col) in FAM.items():
            fs = [f for f, _, fm in TASKS if fm == fam]
            curves = []
            for f in fs:
                d = glue[f]
                y = uniform_filter1d(d[m].values, 9)
                ax.plot(d.n_examples, y, color=col, lw=0.8, alpha=0.35)
                curves.append(y)
            ax.plot(glue[fs[0]].n_examples, np.mean(curves, 0), color=col, lw=2.6, label=fname)
        ax.set_title(name)
        ax.set_xlabel("Number of in-context examples")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("GLUE metrics vs. number of examples, record layer 33 (thin = individual task, thick = group mean)",
                 fontsize=13)
    fig.tight_layout()
    save(fig, out, "03_geometry_overview")


def fig_correlations(glue, late, glue_corr, old_corr, out, record=RECORD, name_out="04a_geometry_vs_accuracy",
                     summary=True):
    """Per-task late geometry vs late accuracy at one record layer; r across the 14 tasks and pooled within the two
    groups (LR/PC1-8/diag vs. the rest), so a group-driven r is visible."""
    meta = {lab: (f, fam) for f, lab, fam in TASKS}
    fig, axs = plt.subplots(1, 4, figsize=(13.33, 3.9))
    for ax, (m, name) in zip(axs, METRICS):
        vals = [glue[meta[lab][0]].loc[lambda d: d.n_examples >= 400, m].mean() for lab in late.index]
        if np.ptp(vals) < 1e-4 * abs(np.mean(vals)):          # saturated: differences at numerical-noise scale
            ax.text(0.5, 0.5, f"Saturated at {np.mean(vals):.6f}\n(range {np.ptp(vals):.0e}):\nnot interpretable",
                    ha="center", va="center", transform=ax.transAxes, fontsize=11, color=INK2)
            ax.set_title(name, fontsize=12)
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            continue
        xs, ys = [], []
        for lab, r in late.iterrows():
            d = glue[meta[lab][0]]
            y = d.loc[d.n_examples >= 400, m].mean()
            ax.scatter(r.acc, y, s=60, color=FAM[r.fam][1], edgecolor="white", linewidth=1.5, zorder=3)
            if lab in ("LR", "PC1", "diag 45°"):
                ax.annotate(lab, (r.acc, y), xytext=(6, 4), textcoords="offset points", fontsize=9, color=INK)
            xs.append(r.acc), ys.append(y)
        rr = pearsonr(xs, ys)[0]
        grp = np.array([late.loc[l, "fam"] == "lin" for l in late.index])
        xw, yw = np.array(xs, float), np.array(ys, float)
        for gv in (True, False):
            xw[grp == gv] -= xw[grp == gv].mean()
            yw[grp == gv] -= yw[grp == gv].mean()
        rw = pearsonr(xw, yw)[0]
        ax.set_title(f"{name}\nr = {rr:+.2f} (within groups {rw:+.2f})", fontsize=12)
        ax.set_xlabel("Accuracy, last 100 examples")
    axs[0].set_ylabel("GLUE value, ≥400 examples")
    handles = [plt.Line2D([], [], color=c, marker="o", ls="", ms=8) for _, c in FAM.values()]
    fig.legend(handles, [n for n, _ in FAM.values()], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.1))
    where = "the final layer, read out by lm_head" if record == 33 else "a middle layer, not read out"
    fig.suptitle(f"Geometry at record layer {record} ({where}) vs. accuracy, 14 tasks. Within groups = "
                 "r after centring each group (LR/PC1-8/diag vs. the rest)", fontsize=13)
    fig.tight_layout()
    save(fig, out, name_out)
    if not summary:
        return

    # correlation summary: GLUE (ours) vs the paper's metrics (partner run), unit = axis x layer x position
    g = pd.read_csv(glue_corr)
    o = pd.read_csv(old_corr)
    o = o[o.subset == "final_layer"].set_index("metric").r
    rows = [("Capacity", "glue_capacity", "capacity_combined"), ("Dimension", "glue_dimension", "dimension_mean"),
            ("Radius", "glue_radius", "radius_mean"), ("Axis alignment", "glue_axis_align", None),
            ("SNR", None, "snr")]
    conds = [("GLUE, LR + PC axes", lambda gm, om: g[(g.subset == "LR+PC only") & (g.metric == gm)].r.item() if gm else np.nan,
              FAM["lin"][1]),
             ("GLUE, all 14 axes", lambda gm, om: g[(g.subset == "all axes") & (g.metric == gm)].r.item() if gm else np.nan,
              FAM["nonlin"][1]),
             ("Paper's metrics (partner run), LR + PC axes", lambda gm, om: o.get(om, np.nan) if om else np.nan,
              FAM["trail"][1])]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.axvline(0, color=INK2, lw=1)
    for j, (cname, get, col) in enumerate(conds):
        for i, (rname, gm, om) in enumerate(rows):
            v = get(gm, om)
            avail = [k for k, (_, gk, _) in enumerate(conds) if np.isfinite(gk(rows[i][1], rows[i][2]))]
            if np.isfinite(v):
                yy = i + (avail.index(j) - (len(avail) - 1) / 2) * 0.22
                ax.plot(v, yy, "o", ms=9, color=col)
                ax.text(v + (0.04 if v >= 0 else -0.04), yy, f"{v:+.2f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=9, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Pearson r with ICL accuracy (final layer, units = axis × layer × position)")
    ax.grid(axis="y", visible=False)
    h = [plt.Line2D([], [], color=c, marker="o", ls="", ms=9) for _, _, c in conds]
    ax.legend(h, [c for c, _, _ in conds], loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=False)
    ax.set_title("Pearson r between geometry metrics and ICL accuracy")
    save(fig, out, "04b_correlation_summary")


def fig_trajectories(glue, out):
    show = ["LR", "PC2", "diag 45°", "PC32", "PC512", "band PC2", "radial", "XOR"]
    meta = {lab: (f, fam) for f, lab, fam in TASKS}
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for k, lab in enumerate(show):
        f, fam = meta[lab]
        d = glue[f]
        x = uniform_filter1d(d.glue_dimension.values, 31)
        y = uniform_filter1d(d.glue_radius.values, 31)
        col = FAM[fam][1]
        ax.plot(x, y, color=col, lw=1.8, ls=STYLES[k % len(STYLES)], alpha=0.9)
        ax.plot(x[0], y[0], "o", color=col, ms=6)
        ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-4], y[-4]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8))
        if fam == "lin":
            ax.annotate(lab, (x[-1], y[-1]), xytext=(-10, -14), textcoords="offset points", fontsize=10)
    ax.annotate("PC32, PC512, band PC2,\nradial, XOR", (75.4, 2.17),
                xytext=(67.5, 2.20), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("Effective dimension")
    ax.set_ylabel("Effective radius")
    handles = [plt.Line2D([], [], color=c, lw=3) for _, c in FAM.values()]
    ax.legend(handles, [n for n, _ in FAM.values()], loc="upper left", frameon=False)
    ax.set_title("Effective dimension vs. effective radius over examples (dot = start, arrow = 490, 31-pt smooth)")
    save(fig, out, "05_geometry_trajectories")


def fig_layers(by_layer, out):
    order = [f for f, _, _ in TASKS]
    lab = {f: l for f, l, _ in TASKS}
    tls = sorted(next(iter(by_layer.values())).keys())
    M = np.array([[by_layer[f][tl] for tl in tls] for f in order])
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(M, cmap=cmap, vmin=0.5, vmax=0.78, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if M[i, j] > 0.66 else INK)
    ax.set_xticks(range(len(tls)), [str(t) for t in tls])
    ax.set_yticks(range(len(order)), [lab[f] for f in order])
    ax.set_xlabel("Labeling layer (layer 0 excluded from the other figures)")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, label="Accuracy, last 100 examples", shrink=0.8)
    ax.set_title("Accuracy by task and labeling layer")
    save(fig, out, "06_accuracy_by_layer")


def fig_learning_table(acc, out):
    """Table: accuracy in the first 50 vs last 100 examples per task, paired t-test across experiments,
    Bonferroni-corrected over the 14 tasks."""
    rows = []
    for f, lab, fam in TASKS:
        a = acc[f]
        early, late = a[:, :50].mean(1), a[:, -100:].mean(1)
        t, p = ttest_rel(late, early)
        rows.append((lab, fam, early.mean(), late.mean(), (late - early).mean(), t, min(1.0, p * len(TASKS))))
    cols = [("Task", 0.04, "left"), ("First 50", 0.33, "right"), ("Last 100", 0.47, "right"),
            ("Gain", 0.60, "right"), ("Paired t", 0.72, "right"), ("p (Bonferroni)", 0.97, "right")]
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.axis("off")
    n = len(rows)
    y = lambda i: 1 - (i + 1.6) / (n + 2)
    for name, x, ha in cols:
        ax.text(x, y(-1), name, ha=ha, va="center", fontsize=12, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.plot([0.0, 1.0], [y(-0.45)] * 2, color=INK2, lw=1, transform=ax.transAxes, clip_on=False)
    prev = None
    for i, (lab, fam, e, l, g, t, p) in enumerate(rows):
        if prev is not None and fam != prev:
            ax.plot([0.0, 1.0], [y(i - 0.5)] * 2, color=GRID, lw=1, transform=ax.transAxes, clip_on=False)
        prev = fam
        ax.plot(0.015, y(i), "o", ms=8, color=FAM[fam][1], transform=ax.transAxes, clip_on=False)
        cells = [lab, f"{e:.3f}", f"{l:.3f}", f"{g:+.3f}", f"{t:.1f}", f"{p:.0e}".replace("e-0", "e-")]
        for (name, x, ha), v in zip(cols, cells):
            ax.text(x, y(i), v, ha=ha, va="center", fontsize=11, color=INK if name == "Task" else INK2,
                    transform=ax.transAxes)
    handles = [plt.Line2D([], [], color=c, marker="o", ls="", ms=8) for _, c in FAM.values()]
    fig.legend(handles, [n_ for n_, _ in FAM.values()], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.02))
    ax.set_title("Accuracy in the first 50 vs. last 100 examples\n(layers 8-33, paired t-test across 100 "
                 "experiments, Bonferroni-corrected over 14 tasks)", fontsize=12)
    save(fig, out, "07_learning_significance")


def corr_by_record_layer(glue_dir, late, records=(0, 8, 16, 24, 33)):
    """Pearson r (overall and within groups) between each task's late GLUE value and late accuracy, per record
    layer. Saturated metrics (spread < 1e-4 of the mean) give NaN."""
    meta = {lab: (f, fam) for f, lab, fam in TASKS}
    grp = np.array([late.loc[l, "fam"] == "lin" for l in late.index])
    acc = late.acc.to_numpy()
    rows = []
    for rl in records:
        g = load_glue(glue_dir, rl)
        for m, name in METRICS:
            v = np.array([g[meta[l][0]].loc[lambda d: d.n_examples >= 400, m].mean() for l in late.index])
            if np.ptp(v) < 1e-4 * abs(v.mean()):
                rows.append((rl, name, np.nan, np.nan))
                continue
            xw, yw = acc.copy(), v.copy()
            for gv in (True, False):
                xw[grp == gv] -= xw[grp == gv].mean()
                yw[grp == gv] -= yw[grp == gv].mean()
            rows.append((rl, name, pearsonr(acc, v)[0], pearsonr(xw, yw)[0]))
    return pd.DataFrame(rows, columns=["record_layer", "metric", "r_all", "r_within"])


def fig_corr_by_layer(glue_dir, late, out):
    df = corr_by_record_layer(glue_dir, late)
    df.round(3).to_csv(out / "08_correlation_by_record_layer.csv", index=False)
    fig, axs = plt.subplots(1, 4, figsize=(13.33, 3.9), sharey=True)
    for ax, (_, name) in zip(axs, METRICS):
        d = df[df.metric == name]
        for col, lab, c in (("r_all", "Overall (14 tasks)", FAM["lin"][1]),
                            ("r_within", "Within groups", FAM["nonlin"][1])):
            ax.plot(d.record_layer, d[col], "-o", color=c, lw=2, ms=7, label=lab)
        for rl in d.record_layer[d.r_all.isna()]:
            ax.text(rl, 0.0, "saturated", rotation=90, ha="center", va="center", fontsize=9, color=INK2)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(name)
        ax.set_xticks([0, 8, 16, 24, 33])
        ax.set_xlabel("Record layer")
        ax.set_ylim(-1.05, 1.05)
    axs[0].set_ylabel("Pearson r with accuracy")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Correlation of late GLUE metrics with late accuracy by record layer (labeling layers 8-33, "
                 "layer 33 = input to lm_head)", fontsize=13)
    fig.tight_layout()
    save(fig, out, "08_correlation_by_record_layer")


def main():
    ap = argparse.ArgumentParser()
    for a in ("exp_dir", "prep_dir", "glue_dir", "glue_corr", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    acc, by_layer = load_accuracy(args.exp_dir)
    glue = load_glue(args.glue_dir)
    fig_gallery(args.prep_dir, args.out)
    late = fig_accuracy(acc, args.out)
    fig_geometry(glue, args.out)
    fig_correlations(glue, late, args.glue_corr, args.exp_dir / "geometry" / "geometry_accuracy_correlations.csv",
                     args.out)
    fig_correlations(load_glue(args.glue_dir, 16), late, args.glue_corr, None, args.out, record=16,
                     name_out="04c_geometry_vs_accuracy_layer16", summary=False)
    fig_trajectories(glue, args.out)
    fig_layers(by_layer, args.out)
    fig_learning_table(acc, args.out)
    fig_corr_by_layer(args.glue_dir, late, args.out)


if __name__ == "__main__":
    main()
