"""Does Gemma learn a tangled rule in context once the rule is handed to it as a straight-line feature?

At layer 16, every token of each example sentence gets an extra component along one new direction u, proportional
to the rule's own score for that sentence (for XOR: PC1 x PC2). Inside the model the rule is then a straight line
along u, with the same spread as PC2 has (alpha = 1) or three times that (alpha = 3). u is a random direction
orthogonal to the top 64 principal components. Nothing else is changed, and no label information is added: the
feature depends only on the sentence.

The same feature is also written along the PC2 direction itself (alpha = 3, so that direction then mostly carries
the rule). PC2 is a direction Gemma demonstrably learns from, so this separates "the rule is not available as a
straight line" from "the straight line lies along a direction Gemma does not read".

Conditions
  XOR    : no change | feature along u at alpha 1 | alpha 3 | alpha 3 shuffled across sentences (control)
           | feature along PC2 at alpha 3
  Radial : feature along u at alpha 1 | alpha 3 | feature along PC2 at alpha 3
  PC2    : XOR feature along u at alpha 3 (control: a learned rule should stay learned)

Run from the repo root as a GPU Slurm job:  .venv/bin/python -m mechanism.feature_rescue [--runs 20]
"""
import argparse

import numpy as np
import pandas as pd

from mechanism.common import DISPLAY, LABEL_LAYER, OUT, PREP, build_prompt, forward_probs, late_accuracy, load_model, sample_run, score_table

N_EXAMPLES, LAST = 500, 100
# (rule that sets the labels, rule whose score is injected, alpha, shuffled, direction)
CONDITIONS = [("xor_pc1_pc2", None, 0.0, False, "u"), ("xor_pc1_pc2", "xor_pc1_pc2", 1.0, False, "u"),
              ("xor_pc1_pc2", "xor_pc1_pc2", 3.0, False, "u"), ("xor_pc1_pc2", "xor_pc1_pc2", 3.0, True, "u"),
              ("xor_pc1_pc2", "xor_pc1_pc2", 3.0, False, "PC2"),
              ("radial_pc1_pc2", "radial_pc1_pc2", 1.0, False, "u"), ("radial_pc1_pc2", "radial_pc1_pc2", 3.0, False, "u"),
              ("radial_pc1_pc2", "radial_pc1_pc2", 3.0, False, "PC2"), ("pcascore_pc2", "xor_pc1_pc2", 3.0, False, "u")]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args()
    import torch
    from analysis.classifiers import load_clf_dispatch
    model, tok = load_model()
    clf = load_clf_dispatch(PREP / "hidden_mean_classifiers_pcascore_pc1.pkl")[LABEL_LAYER]
    comps = torch.as_tensor(clf.components_).float().cpu(); stds = torch.as_tensor(clf.score_std_list).float().cpu()
    g = torch.Generator().manual_seed(0); u = torch.randn(comps.shape[1], generator=g)
    u = u - comps[:64].T @ (comps[:64] @ u); u = u / u.norm()
    sigma2 = float(stds[1])                                                    # spread of PC2 scores at layer 16
    print(f"PC1 std {float(stds[0]):.2f}, PC2 std {sigma2:.2f}; |u.PC1| {float((comps[0] @ u).abs()):.1e}", flush=True)
    tables = {a: score_table(a) for a in {c[0] for c in CONDITIONS} | {c[1] for c in CONDITIONS if c[1]}}
    feat = {a: (t[LABEL_LAYER] / t[LABEL_LAYER].std()) for a, t in tables.items()}                # unit-spread rule score per sentence
    state = {"delta": None}

    def hook(module, inputs, output):
        if state["delta"] is None:
            return None
        is_tuple = isinstance(output, tuple); h = output[0] if is_tuple else output
        if "check" in state:                                                    # projection on u, per sentence, before the change
            state["before"] = torch.stack([(h[0, t].float() @ state["u"]).mean() for t in state["check"]]).cpu()
        h = h.clone(); h[0].index_add_(0, state["tok_idx"], state["delta"].to(h.dtype))
        if "check" in state:
            state["after"] = torch.stack([(h[0, t].float() @ state["u"]).mean() for t in state["check"]]).cpu()
        return (h,) + output[1:] if is_tuple else h

    handle = model.model.layers[LABEL_LAYER].register_forward_hook(hook)
    rows = []; rng = np.random.default_rng(0)
    try:
        directions = {"u": u, "PC2": comps[1] / comps[1].norm()}
        for label_axis, feat_axis, alpha, shuffled, direction in CONDITIONS:
            cname = "no change" if feat_axis is None else f"{DISPLAY[feat_axis]} feature x{alpha:g} along {direction}" + (" shuffled" if shuffled else "")
            for run in range(args.runs):
                sampled = sample_run(tables[label_axis], run, N_EXAMPLES)
                f = None
                if feat_axis is not None:
                    f = feat[feat_axis].loc[sampled.index].to_numpy().astype(np.float32)
                    if shuffled: f = rng.permutation(f)
                for flip in (False, True):
                    p = build_prompt(tok, sampled, LABEL_LAYER, flip); dev = model.device
                    state.pop("check", None); state["delta"] = None
                    if f is not None:
                        tok_idx = np.concatenate(p["sent_tokens"]); per_tok = np.concatenate([np.full(len(t), f[k]) for k, t in enumerate(p["sent_tokens"])])
                        state["u"] = directions[direction].to(dev); state["tok_idx"] = torch.as_tensor(tok_idx, device=dev)
                        state["delta"] = (alpha * sigma2) * torch.as_tensor(per_tok, device=dev)[:, None] * state["u"][None, :]
                        if run == 0 and not flip:
                            state["check"] = [torch.as_tensor(t, device=dev) for t in p["sent_tokens"]]
                    probs = forward_probs(model, tok, p)
                    if "check" in state:
                        shift = (state["after"] - state["before"]).numpy()
                        print(f"[{DISPLAY[label_axis]} | {cname}] projection on the direction: spread before {state['before'].std():.2f}, after {state['after'].std():.2f}; "
                              f"corr(shift, feature) {np.corrcoef(shift, f)[0, 1]:.3f}; corr(after, shown-rule score) "
                              f"{np.corrcoef(state['after'].numpy(), sampled[LABEL_LAYER].to_numpy())[0, 1]:.3f}", flush=True)
                    rows.append(dict(label_rule=DISPLAY[label_axis], condition=cname, run=run, flip=int(flip),
                                     acc=float((probs.argmax(-1) == p["labels"])[-LAST:].mean()),
                                     acc_first100=float((probs.argmax(-1) == p["labels"])[:100].mean())))
            d = pd.DataFrame([r for r in rows if r["label_rule"] == DISPLAY[label_axis] and r["condition"] == cname])
            print(f"== {DISPLAY[label_axis]} | {cname}: late accuracy {d.acc.mean():.3f}", flush=True)
    finally:
        handle.remove()
    df = pd.DataFrame(rows); df.to_csv(OUT / "feature_rescue_runs.csv", index=False)
    per_run = df.groupby(["label_rule", "condition", "run"])[["acc", "acc_first100"]].mean().reset_index()
    summ = per_run.groupby(["label_rule", "condition"]).agg(acc=("acc", "mean"), sem=("acc", "sem"), acc_first100=("acc_first100", "mean")).reset_index()
    summ.to_csv(OUT / "feature_rescue.csv", index=False)
    print(f"\nAccuracy on examples {N_EXAMPLES - LAST + 1}-{N_EXAMPLES} (rule drawn at layer {LABEL_LAYER})\n", summ.round(3).to_string(index=False))
    print("\nMain experiment, same label layer, for reference:", {DISPLAY[a]: round(late_accuracy(a)[0], 3) for a in ("xor_pc1_pc2", "radial_pc1_pc2", "pcascore_pc2")})


if __name__ == "__main__":
    main()
