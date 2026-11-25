"""Is the XOR task really nonlinear in the model's hidden states?

For each labeling layer, cross-validated probes on the (test-split) hidden states, whose rows are aligned with the
ICL example-score tables, predicting:
  * control labels sign(PC_a) and sign(PC_b)   -> a linear probe SHOULD succeed (shows the probe has enough power),
  * XOR labels                                 -> a linear probe should stay near chance if the task is truly nonlinear;
                                                  an RBF-SVM on the top principal components is a nonlinear reference, and probes on the two defining PC scores
                                                  (oracle2d_*) show what is achievable in principle.
Needs torch only to unpickle the hidden-state file, so run it on a compute node (it does not work on the login node).

Usage: python xor_sanity.py --model gemma3_4b --dataset commonsense [--threshold zero|median] [--out file.csv]
"""
import argparse
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from configs.settings import MODEL_ALIASES, get_prep_dir, get_layer_indices
from xor_task import build_xor_scores, xor_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="commonsense")
    ap.add_argument("--method", default="mean")
    ap.add_argument("--pcs", type=int, nargs=2, default=[1, 2])
    ap.add_argument("--threshold", choices=["zero", "median"], default="zero")
    ap.add_argument("--n_pca", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    d = get_prep_dir(MODEL_ALIASES.get(args.model, args.model), args.dataset)
    a, b = args.pcs
    sa = joblib.load(d / f"hidden_{args.method}_pcascore_pc{a}_example_scores.pkl")
    sb = joblib.load(d / f"hidden_{args.method}_pcascore_pc{b}_example_scores.pkl")
    xor_lab = xor_labels(build_xor_scores(sa, sb, args.threshold))
    data = joblib.load(d / f"hidden_{args.method}_data_Xy.pkl")
    X_test = data["test"]["X"]                      # (n_layers, n_samples, hidden), rows aligned with the score tables
    X_test = X_test.float().numpy() if hasattr(X_test, "numpy") else np.asarray(X_test, dtype=np.float32)
    assert X_test.shape[1] == len(sa), (X_test.shape, len(sa))
    layers = get_layer_indices(X_test.shape[0])      # same sampled labeling layers as the ICL experiments (0,8,16,24,33)
    assert all(L in sa.columns for L in layers), layers

    def sign_label(df, layer):
        thr = np.median(df[layer]) if args.threshold == "median" else 0.0
        return (df[layer].to_numpy() >= thr).astype(int)

    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    rows = []
    for L in layers:
        H = X_test[L]
        targets = {f"PC{a} sign (control)": sign_label(sa, L), f"PC{b} sign (control)": sign_label(sb, L),
                   f"XOR(PC{a},PC{b})": xor_lab[L].to_numpy()}
        lin = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=2000))
        rbf = make_pipeline(StandardScaler(), PCA(args.n_pca, random_state=0), SVC(C=10, gamma="scale"))  # no re-whitening: keep top PCs dominant
        for name, y in targets.items():
            r = {"layer": L, "target": name, "majority": max(y.mean(), 1 - y.mean())}
            r["linear_acc"] = cross_val_score(lin, H, y, cv=cv).mean()
            r["rbf_svm_pca_acc"] = cross_val_score(rbf, H, y, cv=cv).mean()
            # Oracle: probes on just the two PC scores that define the labels (linear should be ~chance on XOR, RBF ~1.0).
            S = np.stack([sa[L].to_numpy(), sb[L].to_numpy()], axis=1)
            r["oracle2d_linear_acc"] = cross_val_score(LogisticRegression(max_iter=1000), S, y, cv=cv).mean()
            r["oracle2d_rbf_acc"] = cross_val_score(SVC(C=10, gamma="scale"), S, y, cv=cv).mean()
            rows.append(r)
            print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    if args.out:
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
