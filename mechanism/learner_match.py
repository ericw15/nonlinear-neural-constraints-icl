"""Which simple learner reproduces Gemma's answers on each rule, mistakes included?

Runs the repo's online learner models (prototype, exemplar, 1-NN, gradient descent, Bayesian, Kalman) on the hidden
states Gemma itself had at each example of the main experiment, with the labels it was shown, and scores each one on
  accuracy  : how often the learner's answer equals the shown label, and
  agreement : how often the learner's answer equals Gemma's answer.
Two representations are used, as in the paper: the label layer (16) and the final layer (33).

Run from the repo root as a Slurm job:  .venv/bin/python -m mechanism.learner_match [--runs 100]
"""
import argparse

import numpy as np
import pandas as pd

from mechanism.common import DISPLAY, EXP, LABEL_LAYER, OUT, RULES

EXTRA = [("lr", "LR"), ("pcascore_pc1", "PC1")]
LATE_FROM = 300   # score the learners on examples shown after this many


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    args = ap.parse_args()
    from analysis.cog_icl import COG_MODELS, eval_cog_models
    from utils import ExperimentStore
    OUT.mkdir(parents=True, exist_ok=True)
    store = ExperimentStore(EXP); tl = store.layer_to_idx[LABEL_LAYER]
    rec = [int(v) for v in store.record_layers]; save_idx = np.asarray(store.save_indices)
    late = save_idx >= LATE_FROM
    rows = []
    for axis, name in [(a, d) for a, d, _ in RULES] + EXTRA:
        hm = store.hiddens(axis); sc = store.scores(axis)
        h = hm[:args.runs, :, tl].float().numpy()                                   # (runs, 2, n_saved, n_record, d)
        h = h.reshape(-1, *h.shape[2:])
        labels = sc["label_scores"][:args.runs, :, tl][:, :, save_idx].reshape(h.shape[0], -1)
        probs = sc["all_example_est_probs"][:args.runs, :, tl][:, :, save_idx].reshape(h.shape[0], -1, 2)
        gemma = probs.argmax(-1)
        rows.append(dict(axis=axis, rule=name, repr="-", learner="Gemma", accuracy=float((gemma == labels)[:, late].mean()), agreement=1.0))
        for repr_name, layer in (("label layer", LABEL_LAYER), ("final layer", rec[-1])):
            logits = eval_cog_models(h, labels, record_layer_idx=rec.index(layer))
            for learner, lg in logits.items():
                pred = lg.argmax(-1)
                rows.append(dict(axis=axis, rule=name, repr=repr_name, learner=learner,
                                 accuracy=float((pred == labels)[:, late].mean()), agreement=float((pred == gemma)[:, late].mean())))
        del hm
        print(f"done {name}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "learner_match.csv", index=False)
    ogd = [m for m in COG_MODELS if m.startswith("ogd")]
    for repr_name in ("label layer", "final layer"):
        d = df[df.repr.isin([repr_name, "-"])]
        for metric in ("accuracy", "agreement"):
            t = d.pivot(index="learner", columns="rule", values=metric)
            t.loc["ogd (best)"] = t.loc[[m for m in ogd if m in t.index]].max(); t = t.drop(index=[m for m in ogd if m in t.index])
            print(f"\n{metric} on examples after {LATE_FROM}, learners given {repr_name} states\n", t.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
