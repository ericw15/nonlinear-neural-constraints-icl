"""Does Gemma ever hold a straight-line version of the rule inside, once it has seen examples?

A linear probe is fitted on the hidden states Gemma had at the point of answering (main experiment, rule drawn at
layer 16), separately for each recorded layer and for four stages of the prompt (few to many examples seen).
Two targets:
  answer : the label Gemma should give. True-label and flipped-label runs are pooled, so every sentence appears
           with both answers and only information taken from the examples can separate them.
  rule   : the rule's own label for the sentence, whatever labels the prompt showed.
Train and test sentences never overlap (grouped 5-fold by sentence), so a probe cannot memorise sentences.

Run from the repo root as a Slurm job:  .venv/bin/python -m mechanism.context_probe [--runs 100] [--n_jobs 32]
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mechanism.common import COLOR, EXP, GROUP, LABEL_LAYER, OUT, RULES, sample_run, score_table

WINDOWS = {"1-10": (0, 9), "41-60": (40, 59), "181-200": (180, 199), "401-491": (400, 490)}   # example positions (0-based)


def probe(H, y, groups):
    accs = []
    for tr, te in GroupKFold(5).split(H, y, groups):
        m = make_pipeline(PCA(min(256, len(tr) - 1), random_state=0), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            accs.append(m.fit(H[tr], y[tr]).score(H[te], y[te]))
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--n_jobs", type=int, default=32)
    args = ap.parse_args()
    from utils import ExperimentStore
    OUT.mkdir(parents=True, exist_ok=True)
    store = ExperimentStore(EXP); tl = store.layer_to_idx[LABEL_LAYER]
    rec = [int(v) for v in store.record_layers]; save_idx = np.asarray(store.save_indices)
    rows = []
    for axis, name, _ in RULES:
        tab = score_table(axis); pos = {idx: i for i, idx in enumerate(tab.index)}
        sent = np.stack([[pos[i] for i in sample_run(tab, r, 500).index] for r in range(args.runs)])       # (runs, 500)
        sc = store.scores(axis); shown = sc["label_scores"][:args.runs, :, tl]                               # (runs, 2, 500)
        assert (shown[:, 0] == (sc["original_scores"][:args.runs, 0, tl] >= 0)).all()
        rule = np.repeat(shown[:, :1], 2, axis=1)                                                            # rule label, both conditions
        sent2 = np.repeat(sent[:, None], 2, axis=1)
        gemma = sc["all_example_est_probs"][:args.runs, :, tl].argmax(-1)
        hm = store.hiddens(axis); jobs, keys = [], []
        for wname, (lo, hi) in WINDOWS.items():
            k = np.where((save_idx >= lo) & (save_idx <= hi))[0]; p = save_idx[k]
            h = hm[:args.runs, :, tl][:, :, k].float().numpy()                                               # (runs, 2, n_pos, n_record, d)
            g = sent2[:, :, p].reshape(-1); ya = shown[:, :, p].reshape(-1); yr = rule[:, :, p].reshape(-1)
            acc = float((gemma[:, :, p] == shown[:, :, p]).mean())
            for li, layer in enumerate(rec):
                H = np.ascontiguousarray(h[:, :, :, li].reshape(-1, h.shape[-1]))
                for target, y in (("answer", ya), ("rule", yr)):
                    jobs.append(delayed(probe)(H, y, g)); keys.append(dict(axis=axis, rule=name, window=wname, layer=layer, target=target, gemma_acc=acc, n=len(y)))
        res = Parallel(n_jobs=args.n_jobs)(jobs)
        rows += [dict(k, probe_acc=r) for k, r in zip(keys, res)]
        del hm
        print(f"done {name}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "context_probe.csv", index=False)
    for target in ("answer", "rule"):
        for wname in ("1-10", "401-491"):
            t = df[(df.target == target) & (df.window == wname)].pivot(index="rule", columns="layer", values="probe_acc")
            print(f"\nprobe for the {target} label, examples {wname}; columns = recorded layer\n", t.round(3).to_string(), flush=True)
    plot(df, rec)


def plot(df, rec):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(rec), figsize=(3.6 * len(rec), 7.2), sharey=True, sharex=True)
    xs = list(WINDOWS)
    for r, target in enumerate(("answer", "rule")):
        for c, layer in enumerate(rec):
            ax = axes[r, c]
            for axis, name, _ in RULES:
                d = df[(df.axis == axis) & (df.target == target) & (df.layer == layer)].set_index("window").loc[xs]
                ax.plot(range(len(xs)), d.probe_acc, "-o", color=COLOR[GROUP[axis]], lw=1.6, ms=4)
            ax.axhline(0.5, color="#d9dce3", lw=1); ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0: ax.set_title(f"layer {layer}")
            if r == 1: ax.set_xlabel("Examples seen")
        axes[r, 0].set_ylabel(f"Linear probe accuracy\n({target} label)")
    fig.tight_layout(); fig.savefig(OUT / "context_probe.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
