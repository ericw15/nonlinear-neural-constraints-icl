"""Does the answer depend on reading earlier labels, and on the attention heads that read them most?

Two kinds of intervention at the positions where Gemma answers, on the rules it learns in context:
  heads off     : the output of chosen heads is set to zero there. Chosen = the top 5 / 10 / 20 / 40 label-reading
                  heads from mechanism.attention_patterns, or 10 random other heads (two draws).
  labels hidden : the answering position is not allowed to attend to any earlier label token, in every layer or
                  only in the five layers with global attention. Every other token stays visible.
Everything else in the prompt is processed normally.

Run from the repo root as a GPU Slurm job:  .venv/bin/python -m mechanism.head_ablation [--runs 20]
"""
import argparse
import json

import numpy as np
import pandas as pd

from mechanism.common import DISPLAY, LABEL_LAYER, OUT, build_prompt, forward_probs, load_model, sample_run, score_table

N_EXAMPLES, LAST = 200, 100
AXES = ["pcascore_pc2", "diag_pc1_pc2_a45"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args()
    import torch
    ranking = [tuple(h) for h in json.load(open(OUT / "head_ranking.json"))["heads"]]
    model, tok = load_model()
    L, H, hd = model.config.num_hidden_layers, model.config.num_attention_heads, model.config.head_dim
    rng = np.random.default_rng(0)
    others = [(l, h) for l in range(L) for h in range(H) if (l, h) not in set(ranking)]
    conditions = {"none": [], "top 5": ranking[:5], "top 10": ranking[:10], "top 20": ranking[:20], "top 40": ranking[:40]}
    for k in range(2):
        conditions[f"random 10 ({k + 1})"] = [others[i] for i in rng.choice(len(others), 10, replace=False)]
    global_layers = [i for i, t in enumerate(model.config.layer_types) if t == "full_attention"]
    hide = {"labels hidden, all layers": list(range(L)), "labels hidden, global layers": global_layers}
    state = {"hide_layers": (), "masks": {}}

    def mask_hook(layer):
        def hook(module, args_, kwargs):
            if layer not in state["hide_layers"]:
                return None
            m = kwargs.get("attention_mask"); key = id(m)
            if key not in state["masks"]:
                T = state["T"]; rows = state["score_pos"][:, None]; cols = state["label_pos"][None, :]
                if m is None:      # no mask given means plain causal attention: build it as an additive mask
                    x = kwargs["hidden_states"]; new = torch.zeros(1, 1, T, T, dtype=x.dtype, device=x.device)
                    new.masked_fill_(torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1), torch.finfo(x.dtype).min)
                else:
                    new = m.clone()
                blocked = False if new.dtype == torch.bool else torch.finfo(new.dtype).min
                new[..., rows, cols] = blocked
                state["masks"][key] = new
                if not state.get("reported"):
                    print("attention mask given to the layers:", None if m is None else (m.dtype, tuple(m.shape)), flush=True); state["reported"] = True
            kwargs["attention_mask"] = state["masks"][key]
            return args_, kwargs
        return hook

    def pre_hook(layer):
        def hook(module, args_):
            heads = state["by_layer"].get(layer)
            if not heads:
                return None
            x = args_[0].clone()                                   # (1, T, heads * head_dim): per-head outputs before mixing
            for h in heads:
                x[0, state["score_pos"], h * hd:(h + 1) * hd] = 0
            return (x,)
        return hook

    hooks = [model.model.layers[i].self_attn.o_proj.register_forward_pre_hook(pre_hook(i)) for i in range(L)]
    hooks += [model.model.layers[i].self_attn.register_forward_pre_hook(mask_hook(i), with_kwargs=True) for i in range(L)]
    rows = []
    try:
        for axis in AXES:
            tab = score_table(axis)
            for run in range(args.runs):
                sampled = sample_run(tab, run, N_EXAMPLES)
                for flip in (False, True):
                    p = build_prompt(tok, sampled, LABEL_LAYER, flip)
                    state["score_pos"] = torch.as_tensor(p["score_pos"], device=model.device)
                    state["label_pos"] = torch.as_tensor(p["label_pos"], device=model.device); state["T"] = p["input_ids"].shape[1]
                    for cname in list(conditions) + list(hide):
                        by = {}
                        for l, h in conditions.get(cname, []): by.setdefault(int(l), []).append(int(h))
                        state["by_layer"] = by; state["hide_layers"] = set(hide.get(cname, ())); state["masks"] = {}
                        probs = forward_probs(model, tok, p)
                        rows.append(dict(axis=axis, rule=DISPLAY[axis], run=run, flip=int(flip), condition=cname,
                                         acc=float((probs.argmax(-1) == p["labels"])[-LAST:].mean())))
                    state["masks"] = {}
                print(f"{DISPLAY[axis]} run {run} done", flush=True)
    finally:
        for h in hooks: h.remove()
    df = pd.DataFrame(rows); df.to_csv(OUT / "head_ablation_runs.csv", index=False)
    per_run = df.groupby(["rule", "condition", "run"]).acc.mean().reset_index()
    summ = per_run.groupby(["rule", "condition"]).acc.agg(["mean", "sem"]).reset_index()
    summ.to_csv(OUT / "head_ablation.csv", index=False)
    json.dump({k: [list(map(int, h)) for h in v] for k, v in conditions.items()}, open(OUT / "head_ablation_conditions.json", "w"), indent=1)
    print(f"\nAccuracy on examples {N_EXAMPLES - LAST + 1}-{N_EXAMPLES} under each intervention at the answering positions\n",
          summ.pivot(index="condition", columns="rule", values="mean").loc[list(conditions) + list(hide)].round(3).to_string())
    print("\nsem:\n", summ.pivot(index="condition", columns="rule", values="sem").loc[list(conditions) + list(hide)].round(3).to_string())


if __name__ == "__main__":
    main()
