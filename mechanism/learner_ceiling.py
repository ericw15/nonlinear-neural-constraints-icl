"""Can any simple learner pick up each rule from the labelled sentences Gemma was shown?

Each learner is trained on the first t sentences of a run (the same sentences, in the same order, that Gemma saw in
its prompt) and tested on the pool sentences that run never showed. Sentences are represented by their layer-16
hidden state with no context, the space in which the rules are drawn.

Learners that see the full 2560-dimensional state:
  prototype (nearest class centre), 1-NN, 5-NN, linear (logistic regression), RBF-SVM,
  class-spread (QDA after PCA to 8 dims: uses the classes' covariances, not only their centres).
Learners restricted to the top-k principal components of their own t training sentences (unsupervised):
  5-NN on top 2 / 8 / 32.
Learners told where to look (the two PC scores the rules are built from):
  5-NN in the PC1-PC2 plane, linear on quadratic features of (PC1, PC2).

Run from the repo root as a Slurm job (loading the hidden states needs torch):
  .venv/bin/python -m mechanism.learner_ceiling [--runs 100] [--n_jobs 32]
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, load
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

from mechanism.common import COLOR, DISPLAY, EXP, GROUP, LABEL_LAYER, OUT, PREP, RULES, sample_run, score_table

T_GRID = (10, 25, 50, 100, 200, 300, 400, 500)
FULL = ["prototype", "1-NN", "5-NN", "linear", "RBF-SVM", "class spread"]
TOPK = ["5-NN top-2 PCs", "5-NN top-8 PCs", "5-NN top-32 PCs"]
TOLD = ["5-NN in PC1-PC2 plane", "quadratic in PC1-PC2 plane"]


def prototype_acc(Xtr, ytr, Xte, yte):
    c0, c1 = Xtr[ytr == 0].mean(0), Xtr[ytr == 1].mean(0)
    return float(((((Xte - c1) ** 2).sum(1) < ((Xte - c0) ** 2).sum(1)).astype(int) == yte).mean())


def fit_score(model, Xtr, ytr, Xte, yte):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(model.fit(Xtr, ytr).score(Xte, yte))


def one_run(X, Z, y, order, t):
    """X (N, d) hidden states, Z (N, 2) PC1/PC2 scores, y (N,) labels, order: this run's sentence rows in prompt order."""
    tr = order[:t]; te = np.setdiff1d(np.arange(len(y)), order)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    if min((ytr == 0).sum(), (ytr == 1).sum()) < 2:
        return {}
    k = int(min(5, t)); res = {}
    res["prototype"] = prototype_acc(Xtr, ytr, Xte, yte)
    res["1-NN"] = fit_score(KNeighborsClassifier(1), Xtr, ytr, Xte, yte)
    res["5-NN"] = fit_score(KNeighborsClassifier(k), Xtr, ytr, Xte, yte)
    npc = int(min(128, t - 1))
    P = PCA(npc, random_state=0).fit(Xtr); Ptr, Pte = P.transform(Xtr), P.transform(Xte)
    res["linear"] = fit_score(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), Ptr, ytr, Pte, yte)
    res["RBF-SVM"] = fit_score(make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")), Ptr[:, :min(npc, 32)], ytr, Pte[:, :min(npc, 32)], yte)
    if npc >= 8 and min((ytr == 0).sum(), (ytr == 1).sum()) > 12:
        res["class spread"] = fit_score(QuadraticDiscriminantAnalysis(reg_param=0.1), Ptr[:, :8], ytr, Pte[:, :8], yte)
    for kk in (2, 8, 32):
        if npc >= kk:
            res[f"5-NN top-{kk} PCs"] = fit_score(KNeighborsClassifier(k), Ptr[:, :kk], ytr, Pte[:, :kk], yte)
    res["5-NN in PC1-PC2 plane"] = fit_score(KNeighborsClassifier(k), Z[tr], ytr, Z[te], yte)
    res["quadratic in PC1-PC2 plane"] = fit_score(
        make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), LogisticRegression(C=10.0, max_iter=2000)),
        Z[tr], ytr, Z[te], yte)
    return res


def gemma_curve(axis):
    """Gemma's accuracy at example t+1 (it has then seen t examples), averaged over a +-5% window, per t in T_GRID."""
    z = np.load(EXP / f"scores_{axis}.npz"); meta = np.load(EXP / "metadata.npz")
    tl = [int(v) for v in meta["target_layers"]].index(LABEL_LAYER)
    c = (z["all_example_est_probs"].argmax(-1) == z["label_scores"])[:, :, tl].mean((0, 1))
    return {t: float(c[max(0, int(t * 0.9)):min(len(c), int(t * 1.1) + 1)].mean()) for t in T_GRID}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--n_jobs", type=int, default=32)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    X = load(PREP / "hidden_mean_data_Xy.pkl")["test"]["X"]          # (n_layers, n_sentences, hidden)
    X = np.asarray(X[LABEL_LAYER].float().numpy(), dtype=np.float32)
    s1, s2 = score_table("pcascore_pc1"), score_table("pcascore_pc2")
    Z = np.stack([s1[LABEL_LAYER].to_numpy(), s2[LABEL_LAYER].to_numpy()], axis=1).astype(np.float32)
    print("hidden states", X.shape, "| plane coordinates", Z.shape, flush=True)

    rows = []
    for axis, name, _ in RULES:
        tab = score_table(axis); assert tab["sentences"].equals(s1["sentences"])
        y = (tab[LABEL_LAYER].to_numpy() >= 0).astype(int)
        pos = {idx: i for i, idx in enumerate(tab.index)}
        orders = [np.array([pos[i] for i in sample_run(tab, r, 500).index]) for r in range(args.runs)]
        jobs = [(r, t) for r in range(args.runs) for t in T_GRID]
        out = Parallel(n_jobs=args.n_jobs)(delayed(one_run)(X, Z, y, orders[r], t) for r, t in jobs)
        for (r, t), res in zip(jobs, out):
            rows += [dict(axis=axis, rule=name, run=r, t=t, learner=k, acc=v) for k, v in res.items()]
        g = gemma_curve(axis)
        rows += [dict(axis=axis, rule=name, run=-1, t=t, learner="Gemma (in context)", acc=v) for t, v in g.items()]
        print(f"done {name}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "learner_ceiling_runs.csv", index=False)
    summ = df.groupby(["axis", "rule", "learner", "t"]).acc.agg(["mean", "sem", "count"]).reset_index()
    summ.to_csv(OUT / "learner_ceiling.csv", index=False)
    tab = summ[summ.t == 500].pivot(index="learner", columns="rule", values="mean")
    order = ["Gemma (in context)"] + FULL + TOPK + TOLD
    tab = tab.reindex([o for o in order if o in tab.index])[[DISPLAY[a] for a, _, _ in RULES]]
    print("\nAccuracy on unseen sentences after 500 examples (Gemma: accuracy near example 500)\n", tab.round(3).to_string(), flush=True)
    plot(summ)


def plot(summ):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    show = [("Gemma (in context)", "#1d2433", "-", 3.0), ("prototype", "#257de0", "-", 2.0), ("5-NN", "#00b894", "-", 2.0),
            ("linear", "#6a4ce2", "-", 2.0), ("class spread", "#b8860b", "-", 2.0), ("5-NN top-2 PCs", "#00b894", "--", 2.0),
            ("quadratic in PC1-PC2 plane", "#d6336c", ":", 2.4)]
    fig, axes = plt.subplots(1, len(RULES), figsize=(4.1 * len(RULES), 4.4), sharey=True)
    for ax, (axis, name, _) in zip(axes, RULES):
        d = summ[summ.axis == axis]
        for lr, c, ls, lw in show:
            e = d[d.learner == lr].sort_values("t")
            ax.plot(e.t, e["mean"], color=c, ls=ls, lw=lw, label=lr)
        ax.axhline(0.5, color="#d9dce3", lw=1); ax.set_xscale("log"); ax.set_title(name, color=COLOR[GROUP[axis]])
        ax.set_xlabel("Labelled examples seen"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy on new sentences"); axes[0].set_ylim(0.4, 1.02); axes[-1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "learner_ceiling.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
