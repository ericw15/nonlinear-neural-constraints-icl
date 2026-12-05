"""Build labeling axes for three more label rules in the plane of two PC axes (companion to xor_task.py).

As in xor_task.py, a rule is just an example-scores file whose per-layer score has the right sign, because the ICL
pipeline shows the label `int(score >= 0)`. With z_a, z_b the std-normalised scores of PC a and PC b at one layer:

  diag    linear cut through the origin, rotated by `angle` degrees from the PC a axis (control: still linear):
              score = cos(angle) * z_a + sin(angle) * z_b
          0 deg is PC a itself, 90 deg is PC b, 45 deg is "z_a + z_b >= 0", 135 deg is "z_b - z_a >= 0".
          Axis name: diag_pc{a}_pc{b}_a{angle}  (+ '_med' with --threshold median)
  band    a band on ONE PC (nonlinear, 1-D): label 1 = outside the band (either tail), 0 = inside.
              u = z - median(z);  score = |u| - median(|u|)
          Axis name: band_pc{a}, band_pc{b}
  radial  inside/outside a circle (nonlinear, 2-D): label 1 = outside, 0 = inside.
              score = r^2 - median(r^2),  r^2 = z_a^2 + z_b^2
          Axis name: radial_pc{a}_pc{b}

band and radial are 50/50 at every layer by construction (median threshold). diag uses threshold 0 by default, the
same convention as the built-in PC axes and xor_pc1_pc2, so it is directly comparable to them.

Reads  results/<model>/<dataset>/hidden_<method>_pcascore_pc{a,b}_example_scores.pkl
Writes results/<model>/<dataset>/hidden_<method>_<axis name>_example_scores.pkl   (never overwrites without --overwrite)
Then run them like any other axis:  neurofeedback.py --axes <axis name>  /  slurm/submit_sharded.sh --axes "<names>"

After writing, prints a check per rule at the sampled labeling layers, using only the two PC scores:
  frac1  fraction of label 1 (want ~0.5)
  sgnA/sgnB  accuracy of guessing the label from the sign of one PC alone
  lin2d  5-fold accuracy of a linear probe on (z_a, z_b): ~1.0 for diag, ~0.5 for band and radial
  rbf2d  5-fold accuracy of an RBF-SVM on (z_a, z_b): ~1.0 for every rule (the rule is learnable in principle)

pandas/joblib/sklearn only (no torch), so it runs on the login node.

Usage: python rule_tasks.py --model gemma3_4b --dataset commonsense [--rules diag band radial] [--pcs 1 2]
                            [--angles 45 135] [--threshold zero|median] [--overwrite] [--dry_run]
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd

from configs.settings import MODEL_ALIASES, get_prep_dir

CHECK_LAYERS = (0, 8, 16, 24, 33)


def _layers(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c != "sentences"]


def _check_aligned(sa: pd.DataFrame, sb: pd.DataFrame) -> list:
    if not sa["sentences"].equals(sb["sentences"]):
        raise ValueError("The two score tables are not over the same sentences in the same order")
    if _layers(sa) != _layers(sb):
        raise ValueError("The two score tables have different layer columns")
    return _layers(sa)


def _table(cols: dict, sentences) -> pd.DataFrame:
    out = pd.DataFrame(cols)
    out["sentences"] = np.asarray(sentences)
    return out


def build_diag_scores(sa: pd.DataFrame, sb: pd.DataFrame, angle_deg: float, threshold: str = "zero") -> pd.DataFrame:
    """Linear cut rotated by angle_deg from the PC a axis. threshold='median' recentres each layer to exactly 50/50."""
    if threshold not in ("zero", "median"):
        raise ValueError("threshold must be 'zero' or 'median'")
    c, s = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
    cols = {}
    for L in _check_aligned(sa, sb):
        p = c * sa[L].to_numpy() + s * sb[L].to_numpy()
        cols[L] = (p - np.median(p) if threshold == "median" else p).astype(sa[L].dtype)
    return _table(cols, sa["sentences"])


def build_band_scores(s: pd.DataFrame) -> pd.DataFrame:
    """Band on one PC, centred on the layer's median; label 1 = outside the band, 50/50 by construction."""
    cols = {}
    for L in _layers(s):
        u = np.abs(s[L].to_numpy() - np.median(s[L].to_numpy()))
        cols[L] = u - np.median(u)
    return _table(cols, s["sentences"])


def build_radial_scores(sa: pd.DataFrame, sb: pd.DataFrame) -> pd.DataFrame:
    """Inside/outside a circle around the origin; label 1 = outside, 50/50 by construction."""
    cols = {}
    for L in _check_aligned(sa, sb):
        r2 = sa[L].to_numpy() ** 2 + sb[L].to_numpy() ** 2
        cols[L] = r2 - np.median(r2)
    return _table(cols, sa["sentences"])


def diag_axis_name(a: int, b: int, angle_deg: int, threshold: str = "zero") -> str:
    return f"diag_pc{a}_pc{b}_a{angle_deg}" + ("_med" if threshold == "median" else "")


def build_all(sa, sb, a, b, rules, angles, threshold) -> dict:
    """{axis name: score table} for the requested rules."""
    out = {}
    if "diag" in rules:
        for ang in angles:
            out[diag_axis_name(a, b, ang, threshold)] = build_diag_scores(sa, sb, ang, threshold)
    if "band" in rules:
        out[f"band_pc{a}"] = build_band_scores(sa)
        out[f"band_pc{b}"] = build_band_scores(sb)
    if "radial" in rules:
        out[f"radial_pc{a}_pc{b}"] = build_radial_scores(sa, sb)
    return out


def check_rule(name: str, table: pd.DataFrame, sa: pd.DataFrame, sb: pd.DataFrame) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.svm import SVC
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    rows = []
    for L in [L for L in CHECK_LAYERS if L in table.columns]:
        y = (table[L].to_numpy() >= 0).astype(int)
        za, zb = sa[L].to_numpy(), sb[L].to_numpy()
        sgn = lambda z: max(((z >= 0) == y).mean(), ((z < 0) == y).mean())
        Z = np.stack([za, zb], axis=1)
        rows.append({"axis": name, "layer": L, "frac1": y.mean(), "sgnA": sgn(za), "sgnB": sgn(zb),
                     "lin2d": cross_val_score(LogisticRegression(max_iter=1000), Z, y, cv=cv).mean(),
                     "rbf2d": cross_val_score(SVC(C=10, gamma="scale"), Z, y, cv=cv).mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="commonsense")
    ap.add_argument("--method", default="mean")
    ap.add_argument("--rules", nargs="+", choices=["diag", "band", "radial"], default=["diag", "band", "radial"])
    ap.add_argument("--pcs", type=int, nargs=2, default=[1, 2])
    ap.add_argument("--angles", type=int, nargs="+", default=[45, 135], help="diag orientations in whole degrees")
    ap.add_argument("--threshold", choices=["zero", "median"], default="zero", help="diag only")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="print the check, write nothing")
    args = ap.parse_args()

    a, b = args.pcs
    d = get_prep_dir(MODEL_ALIASES.get(args.model, args.model), args.dataset)
    sa = joblib.load(d / f"hidden_{args.method}_pcascore_pc{a}_example_scores.pkl")
    sb = joblib.load(d / f"hidden_{args.method}_pcascore_pc{b}_example_scores.pkl")

    checks = []
    for name, table in build_all(sa, sb, a, b, args.rules, args.angles, args.threshold).items():
        dst = d / f"hidden_{args.method}_{name}_example_scores.pkl"
        if args.dry_run:
            status = "dry run, not written"
        elif dst.exists() and not args.overwrite:
            old = joblib.load(dst)
            same = _layers(old) == _layers(table) and np.allclose(old[_layers(old)].to_numpy(), table[_layers(table)].to_numpy())
            status = "exists, kept (" + ("identical" if same else "DIFFERENT from what this script builds; --overwrite to replace") + ")"
        else:
            tmp = dst.with_name("tmp_" + dst.name)
            joblib.dump(table, tmp)
            os.replace(tmp, dst)
            status = "written"
        print(f"{name:24s} {status}: {dst}")
        checks.append(check_rule(name, table, sa, sb))
    print()
    print(pd.concat(checks).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
