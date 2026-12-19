"""At which depth does the separation of a rule's two classes predict how well Gemma learns the rule in context?

For every rule (14) and every layer the rule was drawn at (0, 8, 16, 24, 33), the sentences' labels are fixed.
Simple learners are then trained on 500 labeled sentences and tested on the other 700, using the sentences'
activity (each sentence alone, no examples) at every layer 0..33 in turn:
  class centers        nearest class average, raw activity
  class centers (unit) the same after centering and scaling every sentence to unit length
  5 nearest neighbors  raw activity
  straight line        logistic regression on the top 128 principal components of the training sentences
Each learner's accuracy at each layer is then compared with Gemma's in-context accuracy across the 70 conditions.
If Gemma compares class centers at a particular depth, class-center accuracy at that depth should track Gemma's
accuracy, and should do so better than the other learners.

Run from the repo root as a Slurm job:  .venv/bin/python -m mechanism.center_separation [--draws 20] [--n_jobs 32]
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, load
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from mechanism.common import OUT, PREP, late_accuracy, sample_run, score_table

RULES = [("lr", "LR", "straight"), ("pcascore_pc1", "PC1", "straight"), ("pcascore_pc2", "PC2", "straight"),
         ("pcascore_pc4", "PC4", "straight"), ("pcascore_pc8", "PC8", "straight"), ("pcascore_pc32", "PC32", "minor axis"),
         ("pcascore_pc128", "PC128", "minor axis"), ("pcascore_pc512", "PC512", "minor axis"),
         ("diag_pc1_pc2_a45", "Diagonal 45°", "straight"), ("diag_pc1_pc2_a135", "Diagonal 135°", "straight"),
         ("band_pc1", "Band on PC1", "tangled"), ("band_pc2", "Band on PC2", "tangled"),
         ("radial_pc1_pc2", "Radial", "tangled"), ("xor_pc1_pc2", "XOR", "tangled")]
LABEL_LAYERS = (0, 8, 16, 24, 33)
LEARNERS = ["class centers", "class centers (unit)", "5 nearest neighbors", "straight line"]
COLOR = {"straight": "#257de0", "minor axis": "#5b6475", "tangled": "#f47230"}


def centers_acc(Xtr, ytr, Xte, yte):
    c0, c1 = Xtr[ytr == 0].mean(0), Xtr[ytr == 1].mean(0)
    return float(((((Xte - c1) ** 2).sum(1) < ((Xte - c0) ** 2).sum(1)).astype(int) == yte).mean())


def one_layer(Xm, Y, splits):
    """Xm (N, d) activity at one layer; Y (C, N) labels for C conditions; splits: list of (train rows, test rows).
    Returns accuracy (C, n_learners) averaged over splits."""
    out = np.full((len(splits), Y.shape[0], len(LEARNERS)), np.nan, dtype=np.float32)
    for s, (tr, te) in enumerate(splits):
        Xtr, Xte = Xm[tr], Xm[te]
        mu = Xtr.mean(0)
        Utr = Xtr - mu; Utr /= np.linalg.norm(Utr, axis=1, keepdims=True) + 1e-8
        Ute = Xte - mu; Ute /= np.linalg.norm(Ute, axis=1, keepdims=True) + 1e-8
        D = (Xte ** 2).sum(1)[:, None] + (Xtr ** 2).sum(1)[None, :] - 2 * Xte @ Xtr.T
        nn5 = np.argpartition(D, 5, axis=1)[:, :5]
        P = PCA(128, random_state=0).fit(Xtr); Ptr, Pte = P.transform(Xtr), P.transform(Xte)
        sd = Ptr.std(0) + 1e-8; Ptr, Pte = Ptr / sd, Pte / sd
        for c in range(Y.shape[0]):
            ytr, yte = Y[c, tr], Y[c, te]
            if min((ytr == 0).sum(), (ytr == 1).sum()) < 5:
                continue
            out[s, c, 0] = centers_acc(Xtr, ytr, Xte, yte)
            out[s, c, 1] = centers_acc(Utr, ytr, Ute, yte)
            out[s, c, 2] = float(((ytr[nn5].mean(1) > 0.5).astype(int) == yte).mean())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out[s, c, 3] = LogisticRegression(C=1.0, max_iter=1000).fit(Ptr, ytr).score(Pte, yte)
    return np.nanmean(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--n_jobs", type=int, default=32)
    ap.add_argument("--layer_step", type=int, default=1, help="measure every k-th layer (test runs)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    X = load(PREP / "hidden_mean_data_Xy.pkl")["test"]["X"]                      # (n_layers, n_sentences, hidden)
    X = np.asarray(X.float().numpy(), dtype=np.float32); n_layers, N, _ = X.shape
    layers = list(range(0, n_layers, args.layer_step))
    tabs = {a: score_table(a) for a, _, _ in RULES}; ref = tabs["lr"]
    conds = [(a, name, grp, LL) for a, name, grp in RULES for LL in LABEL_LAYERS]
    Y = np.stack([(tabs[a][LL].to_numpy() >= 0).astype(int) for a, _, _, LL in conds])
    pos = {idx: i for i, idx in enumerate(ref.index)}
    splits = []
    for r in range(args.draws):
        tr = np.array([pos[i] for i in sample_run(ref, r, 500).index]); splits.append((tr, np.setdiff1d(np.arange(N), tr)))
    print(f"{len(conds)} conditions, {len(layers)} layers, {args.draws} draws", flush=True)
    res = Parallel(n_jobs=args.n_jobs)(delayed(one_layer)(X[m], Y, splits) for m in layers)   # each (C, n_learners)
    A = np.stack(res)                                                             # (n_measured_layers, C, n_learners)
    gemma = np.array([late_accuracy(a, LL)[0] for a, _, _, LL in conds])
    rows = [dict(axis=a, rule=name, group=grp, label_layer=LL, measure_layer=m, learner=LEARNERS[k], acc=float(A[i, c, k]), gemma_acc=float(gemma[c]))
            for i, m in enumerate(layers) for c, (a, name, grp, LL) in enumerate(conds) for k in range(len(LEARNERS))]
    df = pd.DataFrame(rows); df.to_csv(OUT / "center_separation.csv", index=False)

    LLs = np.array([c[3] for c in conds])
    subsets = {"all 70 conditions": np.ones(len(conds), bool), "label layers 8-33 (56)": LLs != 0, "label layer 16 (14)": LLs == 16}
    summ = []
    for sname, mask in subsets.items():
        for k, learner in enumerate(LEARNERS):
            for i, m in enumerate(layers):
                x = A[i, mask, k]; ok = ~np.isnan(x)
                summ.append(dict(subset=sname, learner=learner, measure_layer=m, r=float(np.corrcoef(x[ok], gemma[mask][ok])[0, 1]),
                                 mean_abs_diff=float(np.abs(x[ok] - gemma[mask][ok]).mean()), n=int(ok.sum())))
    summ = pd.DataFrame(summ); summ.to_csv(OUT / "center_separation_summary.csv", index=False)
    for sname in subsets:
        d = summ[summ.subset == sname]
        print(f"\n== {sname}: correlation of learner accuracy with Gemma's accuracy, by layer where the learner is run")
        print(d.pivot(index="measure_layer", columns="learner", values="r")[LEARNERS].round(3).to_string())
        best = d.loc[d.groupby("learner").r.idxmax(), ["learner", "measure_layer", "r", "mean_abs_diff"]]
        print("best layer per learner:\n", best.round(3).to_string(index=False), flush=True)
    # the label layer itself: learner run at the same layer the rule was drawn at
    diag = [(c, layers.index(LL)) for c, (_, _, _, LL) in enumerate(conds) if LL in layers]
    print("\n== learner run at the rule's own label layer (all conditions)")
    for k, learner in enumerate(LEARNERS):
        x = np.array([A[i, c, k] for c, i in diag]); g = np.array([gemma[c] for c, _ in diag]); ok = ~np.isnan(x)
        print(f"  {learner:22s} r = {np.corrcoef(x[ok], g[ok])[0, 1]:+.3f}   mean abs diff = {np.abs(x[ok] - g[ok]).mean():.3f}")
    plot(summ, A, gemma, conds, layers)


def plot(summ, A, gemma, conds, layers):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = {"class centers": "#257de0", "class centers (unit)": "#7fb2ee", "5 nearest neighbors": "#00b894", "straight line": "#6a4ce2"}
    d = summ[summ.subset == "all 70 conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for learner in LEARNERS:
        e = d[d.learner == learner].sort_values("measure_layer")
        axes[0].plot(e.measure_layer, e.r, color=cols[learner], lw=2, label=learner); axes[1].plot(e.measure_layer, e.mean_abs_diff, color=cols[learner], lw=2)
    axes[0].set_ylabel("Correlation with Gemma's accuracy\n(70 rule x label-layer conditions)"); axes[1].set_ylabel("Mean absolute difference from Gemma's accuracy")
    for ax in axes: ax.set_xlabel("Layer where the learner is run (sentences alone)"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(OUT / "center_separation_by_layer.png", dpi=200); plt.close(fig)

    best = int(d[d.learner == "class centers"].sort_values("r").measure_layer.iloc[-1]); i = layers.index(best)
    fig, axes = plt.subplots(1, len(LEARNERS), figsize=(4.1 * len(LEARNERS), 4.3), sharey=True)
    for k, (ax, learner) in enumerate(zip(axes, LEARNERS)):
        for c, (_, _, grp, _) in enumerate(conds):
            ax.scatter(A[i, c, k], gemma[c], color=COLOR[grp], s=22, alpha=0.8)
        ax.plot([0.45, 1], [0.45, 1], color="#d9dce3", lw=1); ax.set_title(f"{learner}, layer {best}", fontsize=11)
        ax.set_xlabel("Learner accuracy"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Gemma accuracy (examples 401-500)")
    fig.tight_layout(); fig.savefig(OUT / "center_separation_scatter.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
