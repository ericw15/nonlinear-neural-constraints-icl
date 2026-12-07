"""ICL accuracy vs number of examples for arbitrary axes (analogue of Fig. 2 in the paper).

Reads `scores_{axis}.npz` directly (not the cached `prediction_results.pkl`), so it works for any axis name, including
non-PC axes such as `xor_pc1_pc2`, and for runs with any number of experiments. Accuracy is the model's argmax
prediction against the SHOWN label, averaged over the two flip conditions and the kept layers; the band is
+-1 SEM across experiments.

Layers listed in --exclude_layers are dropped (default: 0, see the layer-0 note in the project notes: the zero-threshold
XOR is not clean there because PC1 is skewed). The kept layers are written in the figure title.

An optional baseline directory (e.g. linear-task results from another run) can be overlaid with --baseline_dir; its axes
are drawn with the usual LR=red / PC=viridis colours, the main-directory axes in black/grey.

Needs only numpy/matplotlib/scipy (no torch), so it runs on the login node.

Usage:
    python -m analysis.plot_icl_accuracy --model gemma3_4b --dataset commonsense --axes xor_pc1_pc2 \
        [--baseline_dir <experiment dir>] [--baseline_axes lr pcascore_pc1 ...] [--exclude_layers 0] [--out fig.png]
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.plotter import PLOT_PARAMS, set_mpl, plot_line_with_band
from configs.settings import MODEL_ALIASES, get_experiment_dir, axis_display_name


def load_axis_accuracy(exp_dir: Path, axis: str, exclude_layers=()):
    """Per-experiment accuracy curves for one axis.

    Returns (acc, kept_layers, acc_by_layer):
      acc          (n_exp, n_examples)            mean over flips and kept layers
      kept_layers  list of layer indices used
      acc_by_layer (n_exp, n_layers_kept, n_examples)   mean over flips only
    """
    with np.load(exp_dir / "metadata.npz") as meta:
        target_layers = [int(x) for x in meta["target_layers"]]
    with np.load(exp_dir / f"scores_{axis}.npz") as z:
        probs, labels = z["all_example_est_probs"], z["label_scores"]    # (E,2,L,N,2), (E,2,L,N) shown labels
    if probs.shape[2] != len(target_layers):
        raise ValueError(f"{axis}: {probs.shape[2]} layers in scores but {len(target_layers)} in metadata")
    correct = (probs.argmax(-1) == labels).astype(np.float64)            # labels are 0/1 and index the class axis
    keep = [i for i, l in enumerate(target_layers) if l not in set(exclude_layers)]
    if not keep:
        raise ValueError("all layers excluded")
    by_layer = correct[:, :, keep].mean(axis=1)                          # (E, L_kept, N)
    return by_layer.mean(axis=1), [target_layers[i] for i in keep], by_layer


def _sem(x):
    return x.std(axis=0, ddof=1) / np.sqrt(x.shape[0]) if x.shape[0] > 1 else None


def _summary_row(name, acc):
    e = acc.shape[0]
    def stat(sl):
        per_exp = acc[:, sl].mean(axis=1)
        sem = per_exp.std(ddof=1) / np.sqrt(e) if e > 1 else float("nan")
        return f"{per_exp.mean():.3f} +- {sem:.3f}"
    return f"{name:18s} n_exp={e:3d}  first 50 ex: {stat(slice(0, 50))}   last 100 ex: {stat(slice(-100, None))}"


def pc_colours(axes):
    cmap = plt.get_cmap("viridis_r")
    pcs = [a for a in axes if a.startswith("pcascore_pc")]
    cols = {a: cmap(i / max(len(pcs) - 1, 1)) for i, a in enumerate(pcs)}
    if "lr" in axes:
        cols["lr"] = "red"
    return cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="commonsense")
    ap.add_argument("--exp_dir", type=Path, default=None, help="override the experiment directory")
    ap.add_argument("--axes", nargs="+", default=["xor_pc1_pc2"])
    ap.add_argument("--baseline_dir", type=Path, default=None)
    ap.add_argument("--baseline_axes", nargs="+",
                    default=["lr"] + [f"pcascore_pc{k}" for k in (1, 2, 4, 8, 32, 128, 512)])
    ap.add_argument("--exclude_layers", type=int, nargs="*", default=[0])
    ap.add_argument("--smooth", type=int, default=25, help="moving-average window over examples")
    ap.add_argument("--per_layer", action="store_true", help="also write one figure per layer for the main axes")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    set_mpl()
    model_name = MODEL_ALIASES.get(args.model, args.model)
    exp_dir = args.exp_dir or get_experiment_dir(model_name, model_name, args.dataset)
    out = args.out or (exp_dir / "icl_accuracy.png")

    series, layers_note = [], None            # (label, colour, acc(E,N), linestyle)
    if args.baseline_dir:
        cols = pc_colours(args.baseline_axes)
        for ax_ in args.baseline_axes:
            if not (args.baseline_dir / f"scores_{ax_}.npz").exists():
                print(f"[skip] baseline axis {ax_}: no scores file in {args.baseline_dir}")
                continue
            acc, kept, _ = load_axis_accuracy(args.baseline_dir, ax_, args.exclude_layers)
            series.append((axis_display_name(ax_), cols[ax_], acc, "-"))
    main_cols = ["black", "dimgray", "tab:blue", "tab:orange"]
    by_layer_store = {}
    for i, ax_ in enumerate(args.axes):
        acc, kept, by_layer = load_axis_accuracy(exp_dir, ax_, args.exclude_layers)
        layers_note = kept
        n_main = acc.shape[0]
        by_layer_store[ax_] = (by_layer, kept)
        series.append((axis_display_name(ax_), main_cols[i % len(main_cols)], acc, "-"))

    print(f"layers kept: {layers_note} (excluded: {args.exclude_layers})")
    for label, _, acc, _ in series:
        print(_summary_row(label, acc))

    fig, ax = plt.subplots(figsize=(4.2, 2.8), dpi=200)
    for label, colour, acc, ls in series:
        x = np.arange(acc.shape[1])
        plot_line_with_band(ax, x, acc.mean(axis=0), _sem(acc), color=colour, smooth_window=args.smooth,
                            lw=2.0 if colour in main_cols else 1.2)
        ax.plot([], [], color=colour, lw=2.0, label=label)
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("Number of examples"); ax.set_ylabel("Accuracy (vs shown label)")
    ax.set_title(f"layers {layers_note}, band = ±1 SEM over {n_main} experiments", fontsize=7)
    ax.legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig(out, **PLOT_PARAMS); plt.close()
    print(f"wrote {out}")

    if args.per_layer:
        for ax_ in args.axes:
            by_layer, kept = by_layer_store[ax_]
            fig, a = plt.subplots(figsize=(4.2, 2.8), dpi=200)
            cmap = plt.get_cmap("plasma")
            for j, l in enumerate(kept):
                x = np.arange(by_layer.shape[2])
                plot_line_with_band(a, x, by_layer[:, j].mean(0), _sem(by_layer[:, j]),
                                    color=cmap(j / max(len(kept) - 1, 1)), smooth_window=args.smooth)
                a.plot([], [], color=cmap(j / max(len(kept) - 1, 1)), lw=2, label=f"layer {l}")
            a.axhline(0.5, color="gray", ls=":", lw=0.8)
            a.set_xlabel("Number of examples"); a.set_ylabel("Accuracy (vs shown label)")
            a.set_title(f"{axis_display_name(ax_)}, band = ±1 SEM over {by_layer.shape[0]} experiments", fontsize=7)
            a.legend(fontsize=6, frameon=False)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            p = out.with_name(out.stem + f"_{ax_}_per_layer" + out.suffix)
            plt.tight_layout(); plt.savefig(p, **PLOT_PARAMS); plt.close()
            print(f"wrote {p}")


if __name__ == "__main__":
    main()
