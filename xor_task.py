"""Build the XOR labeling axis from two existing PC axes.

The ICL pipeline turns a per-layer score into a shown label as `int(score >= 0)` (see
`neurofeedback.generate_ICL_examples`). So a nonlinear label rule needs no change to label generation: it only
needs an example-scores file whose per-layer score has the right sign. For XOR of sign(PC_a) and sign(PC_b) the score
is the product s_a * s_b, which is >= 0 exactly when the two signs agree. Scores are std-normalized PC projections
(threshold 0), so the classes are balanced up to the balance of the individual PC signs.

Reads  results/<model>/<dataset>/hidden_<method>_pcascore_pc{a,b}_example_scores.pkl
Writes results/<model>/<dataset>/hidden_<method>_xor_pc{a}_pc{b}[_med]_example_scores.pkl
       (axis name: xor_pc{a}_pc{b}, or xor_pc{a}_pc{b}_med with --threshold median)

Depends on pandas/joblib only (no torch), so it runs anywhere.

Usage: python xor_task.py --model gemma3_4b --dataset commonsense [--pcs 1 2] [--method mean] [--threshold zero|median]
"""
import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from configs.settings import MODEL_ALIASES, get_prep_dir


def xor_axis_name(pc_a: int, pc_b: int, threshold: str = "zero") -> str:
    return f"xor_pc{pc_a}_pc{pc_b}" + ("_med" if threshold == "median" else "")


def build_xor_scores(scores_a: pd.DataFrame, scores_b: pd.DataFrame, threshold: str = "zero") -> pd.DataFrame:
    """Per-layer XOR score table from two PC score tables (same sentences, same layer columns).

    threshold="zero"  : sign relative to 0, the pipeline's convention (scores are mean-centered on the training split).
    threshold="median": sign relative to each layer's median over these sentences, so both marginals are exactly
                        50/50 at every layer. Matters where a PC's score distribution is skewed (e.g. PC1 at layer 0
                        of gemma3_4b: 32% positive), which otherwise lets a single PC partially predict the XOR label.
    """
    if threshold not in ("zero", "median"):
        raise ValueError("threshold must be 'zero' or 'median'")
    if not scores_a["sentences"].equals(scores_b["sentences"]):
        raise ValueError("The two score tables are not over the same sentences in the same order")
    layers = [c for c in scores_a.columns if c != "sentences"]
    if layers != [c for c in scores_b.columns if c != "sentences"]:
        raise ValueError("The two score tables have different layer columns")
    def centered(df, layer):
        x = df[layer].to_numpy()
        return x - np.median(x) if threshold == "median" else x
    out = pd.DataFrame({layer: centered(scores_a, layer) * centered(scores_b, layer) for layer in layers})
    out["sentences"] = scores_a["sentences"].to_numpy()
    return out


def xor_labels(score_table: pd.DataFrame) -> pd.DataFrame:
    """Labels exactly as the ICL pipeline derives them (score >= 0)."""
    layers = [c for c in score_table.columns if c != "sentences"]
    return pd.DataFrame({layer: (score_table[layer].to_numpy() >= 0).astype(int) for layer in layers})


def prep_paths(model: str, dataset: str, method: str, pc_a: int, pc_b: int, threshold: str = "zero"):
    model_name = MODEL_ALIASES.get(model, model)
    d = get_prep_dir(model_name, dataset)
    src = lambda pc: d / f"hidden_{method}_pcascore_pc{pc}_example_scores.pkl"
    dst = d / f"hidden_{method}_{xor_axis_name(pc_a, pc_b, threshold)}_example_scores.pkl"
    return src(pc_a), src(pc_b), dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="commonsense")
    ap.add_argument("--method", default="mean")
    ap.add_argument("--pcs", type=int, nargs=2, default=[1, 2])
    ap.add_argument("--threshold", choices=["zero", "median"], default="zero")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    pc_a, pc_b = args.pcs
    src_a, src_b, dst = prep_paths(args.model, args.dataset, args.method, pc_a, pc_b, args.threshold)
    if dst.exists() and not args.overwrite:
        raise SystemExit(f"{dst} exists; pass --overwrite to rebuild")
    xor = build_xor_scores(joblib.load(src_a), joblib.load(src_b), args.threshold)
    tmp = dst.with_name("tmp_" + dst.name)
    joblib.dump(xor, tmp)
    os.replace(tmp, dst)
    lab = xor_labels(xor)
    print(f"wrote {dst}  ({len(xor)} sentences, {lab.shape[1]} layers)")
    print("fraction label=1 per layer (want ~0.5):", {int(c): round(float(lab[c].mean()), 3) for c in lab.columns[::8]})


if __name__ == "__main__":
    main()
