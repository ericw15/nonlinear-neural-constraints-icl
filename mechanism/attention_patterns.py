"""Which attention heads carry the labels of earlier examples to the point where Gemma answers, and what do they match on?

For rules that Gemma learns in context and rules it does not (all drawn at layer 16), this records, for every
layer and head, how the answering position of each late example attends to
  (a) the label token of every earlier example, and
  (b) the sentence tokens of every earlier example.
It also decodes the answering position's state after every layer into '1' versus '0' (where the answer forms).

Per head it then reports
  label_mass   : share of attention that lands on earlier label tokens
  match_excess : attention on labels equal to the correct answer minus attention on the other labels
  vote_correct : how often the attention-weighted vote of the earlier labels equals the correct answer
  vote_gemma   : how often that vote equals Gemma's answer
  near_plane   : correlation of sentence attention with closeness of the two sentences in the PC1-PC2 plane

Prompts are shorter than in the main experiment (200 examples, not 500): attention patterns have to be computed in
full, which does not fit in GPU memory for 500 examples.

Run from the repo root as a GPU Slurm job:  .venv/bin/python -m mechanism.attention_patterns [--runs 20]
"""
import argparse
import json

import numpy as np
import pandas as pd

from mechanism.common import (COLOR, DISPLAY, GROUP, LABEL_LAYER, OUT, RULES, build_prompt, choice_ids, load_model,
                              sample_run, score_table)

N_EXAMPLES, N_QUERY = 200, 64


def collect(args):
    import torch
    model, tok = load_model(eager_attention=True)
    cfg = model.config; L, Hh = cfg.num_hidden_layers, cfg.num_attention_heads
    layer_types = list(getattr(cfg, "layer_types", []))
    print("global-attention layers:", [i for i, t in enumerate(layer_types) if t == "full_attention"],
          "| sliding window:", cfg.sliding_window, flush=True)
    cid = choice_ids(tok); W = model.lm_head.weight[cid].float()                      # (2, d)
    s1, s2 = score_table("pcascore_pc1"), score_table("pcascore_pc2")
    state = {}

    def attn_hook(layer):
        def hook(module, inputs, output):
            w = output[1]
            assert w is not None, "attention pattern not returned; eager attention is not active"
            w = w[0][:, state["qpos"], :].float()                                     # (heads, Q, T)
            state["lab"][layer] = w[:, :, state["label_pos"]].to(torch.float16).cpu()
            sent = torch.zeros(w.shape[0], w.shape[1], state["n"], device=w.device)
            sent.index_add_(2, state["tok_example"], w[:, :, state["tok_idx"]])
            state["sent"][layer] = sent.to(torch.float16).cpu()
        return hook

    def lens_hook(layer):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            x = model.model.norm(h[0, state["score_pos"]]).float()
            lg = x @ W.to(x.device).T
            state["lens"][layer] = (lg[:, 1] - lg[:, 0]).cpu()
        return hook

    hooks = [model.model.layers[i].self_attn.register_forward_hook(attn_hook(i)) for i in range(L)]
    hooks += [model.model.layers[i].register_forward_hook(lens_hook(i)) for i in range(L)]
    out_dir = OUT / "attention"; out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for axis, name, _ in RULES:
            tab = score_table(axis); rec = {k: [] for k in ("lab", "sent", "lens", "probs", "labels", "z", "score", "run", "flip")}
            for run in range(args.runs):
                sampled = sample_run(tab, run, N_EXAMPLES)
                z = np.stack([s1.loc[sampled.index, LABEL_LAYER], s2.loc[sampled.index, LABEL_LAYER]], 1).astype(np.float32)
                for flip in (False, True):
                    p = build_prompt(tok, sampled, LABEL_LAYER, flip); n = len(p["labels"])
                    dev = model.device
                    tok_idx = np.concatenate(p["sent_tokens"]); tok_ex = np.concatenate([np.full(len(t), k) for k, t in enumerate(p["sent_tokens"])])
                    state.update(n=n, lab={}, sent={}, lens={}, qpos=torch.as_tensor(p["score_pos"][-N_QUERY:], device=dev),
                                 score_pos=torch.as_tensor(p["score_pos"], device=dev), label_pos=torch.as_tensor(p["label_pos"], device=dev),
                                 tok_idx=torch.as_tensor(tok_idx, device=dev), tok_example=torch.as_tensor(tok_ex, device=dev))
                    with torch.inference_mode():
                        ids = p["input_ids"].to(dev)
                        last = model.model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
                        logits = model.lm_head(last[0, state["score_pos"]])[:, cid].float()
                        probs = torch.softmax(logits, -1).cpu().numpy()
                    rec["lab"].append(torch.stack([state["lab"][i] for i in range(L)]).numpy())      # (L, heads, Q, n)
                    rec["sent"].append(torch.stack([state["sent"][i] for i in range(L)]).numpy())
                    rec["lens"].append(torch.stack([state["lens"][i] for i in range(L)]).numpy())    # (L, n)
                    rec["probs"].append(probs); rec["labels"].append(p["labels"]); rec["z"].append(z); rec["score"].append(p["originals"])
                    rec["run"].append(run); rec["flip"].append(int(flip))
                    if run == 0 and not flip:
                        print(f"{name}: {ids.shape[1]} tokens, late accuracy {(probs.argmax(-1) == p['labels'])[-N_QUERY:].mean():.3f}, "
                              f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            np.savez(out_dir / f"{axis}.npz", **{k: np.stack(v) for k, v in rec.items()}, layer_types=np.array(layer_types))
            print(f"saved {name}", flush=True)
    finally:
        for h in hooks: h.remove()


def head_table(axis):
    d = np.load(OUT / "attention" / f"{axis}.npz")
    lab, sent = d["lab"].astype(np.float32), d["sent"].astype(np.float32)             # (P, L, H, Q, n)
    P, L, H, Q, n = lab.shape
    labels = d["labels"]; s = 2.0 * labels - 1                                         # (P, n) shown labels as +-1
    q_idx = np.arange(n - Q, n); sq = s[:, q_idx]                                      # correct answer of each query
    gem = 2.0 * d["probs"].argmax(-1)[:, q_idx] - 1
    earlier = (np.arange(n)[None, :] < q_idx[:, None]).astype(np.float32)              # (Q, n) earlier examples only
    lab = lab * earlier; sent = sent * earlier
    vote = np.einsum("plhqn,pn->plhq", lab, s)                                         # attention-weighted label vote
    mass = lab.sum(-1)
    res = dict(label_mass=mass.mean((0, 3)), sent_mass=sent.sum(-1).mean((0, 3)),
               match_excess=(vote * sq[:, None, None, :]).mean((0, 3)),
               vote_correct=(np.sign(vote) == sq[:, None, None, :]).mean((0, 3)),
               vote_gemma=(np.sign(vote) == gem[:, None, None, :]).mean((0, 3)))
    sent_vote = np.einsum("plhqn,pn->plhq", sent, s)
    res["sent_match_excess"] = (sent_vote * sq[:, None, None, :]).mean((0, 3))
    z = d["z"]; dist = np.linalg.norm(z[:, q_idx, None, :] - z[:, None, :, :], axis=-1)   # (P, Q, n) distance in the plane
    m = np.broadcast_to(earlier[None] > 0, dist.shape)
    x = -dist[m]; x = (x - x.mean()) / x.std()
    near = np.zeros((L, H), dtype=np.float32)
    for l in range(L):
        for h in range(H):
            y = np.log(sent[:, l, h][m] + 1e-6)
            sd = y.std()
            near[l, h] = float(((y - y.mean()) / sd * x).mean()) if sd > 0 else 0.0
    res["near_plane"] = near
    rows = [dict(axis=axis, rule=DISPLAY[axis], layer=l, head=h, global_layer=bool(d["layer_types"][l] == "full_attention"),
                 **{k: float(v[l, h]) for k, v in res.items()}) for l in range(L) for h in range(H)]
    lens = d["lens"]                                                                    # (P, L, n) logit('1') - logit('0')
    lens_acc = ((lens[:, :, q_idx] > 0) == (labels[:, None, q_idx] > 0)).mean((0, 2))
    lens_gemma = ((lens[:, :, q_idx] > 0) == (gem[:, None, :] > 0)).mean((0, 2))
    acc = float((d["probs"].argmax(-1) == labels)[:, q_idx].mean())
    return pd.DataFrame(rows), lens_acc, lens_gemma, acc


def analyse():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    tables, lens, lens_g, acc = {}, {}, {}, {}
    for axis, name, _ in RULES:
        tables[axis], lens[axis], lens_g[axis], acc[axis] = head_table(axis)
    heads = pd.concat(tables.values()); heads.to_csv(OUT / "attention_heads.csv", index=False)
    pd.DataFrame({DISPLAY[a]: lens[a] for a in lens}).rename_axis("layer").to_csv(OUT / "decode_by_layer.csv")
    print("Gemma accuracy on the scored examples (200-example prompts):", {DISPLAY[a]: round(v, 3) for a, v in acc.items()})

    works = [a for a, _, g in RULES if g == "works"]
    rank = (heads[heads.axis.isin(works)].groupby(["layer", "head"])[["match_excess", "label_mass", "vote_correct", "vote_gemma"]]
            .mean().sort_values("match_excess", ascending=False).reset_index())
    top = rank.head(40)
    json.dump(dict(criterion="match_excess averaged over " + ", ".join(DISPLAY[a] for a in works),
                   heads=[[int(r.layer), int(r["head"])] for _, r in top.iterrows()]), open(OUT / "head_ranking.json", "w"), indent=1)
    print("\nTop 15 label-reading heads on the rules Gemma learns:\n", top.head(15).round(4).to_string(index=False))
    cols = {a: heads[heads.axis == a].set_index(["layer", "head"]) for a, _, _ in RULES}
    idx = list(zip(top.layer[:15], top["head"][:15]))
    cmp = pd.DataFrame({f"{DISPLAY[a]} {m}": cols[a].loc[idx, m].values for m in ("match_excess", "vote_correct") for a, _, _ in RULES},
                       index=[f"L{l}H{h}" for l, h in idx])
    print("\nThe same 15 heads on every rule:\n", cmp.round(3).to_string())
    g = heads[["rule", "label_mass", "match_excess", "sent_match_excess", "near_plane"]].groupby("rule")
    summ = pd.concat({"mean": g.mean(), "max": g.max()}, axis=1)
    print("\nAll heads, per rule (mean and max over heads):\n", summ.round(4).to_string())
    print("\nAnswer decoded after each layer, accuracy against the shown label:\n",
          pd.DataFrame({DISPLAY[a]: lens[a] for a in lens}).iloc[[0, 4, 8, 12, 16, 20, 24, 28, 31, 33]].round(3).to_string())

    L, H = heads.layer.max() + 1, heads["head"].max() + 1
    fig, axes = plt.subplots(1, len(RULES), figsize=(2.6 * len(RULES), 7.5), sharey=True)
    vmax = float(np.abs(heads.match_excess).max())
    for ax, (axis, name, _) in zip(axes, RULES):
        Mx = tables[axis].pivot(index="layer", columns="head", values="match_excess").values
        im = ax.imshow(Mx, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        ax.set_title(name, color=COLOR[GROUP[axis]], fontsize=11); ax.set_xlabel("head")
    axes[0].set_ylabel("layer"); fig.colorbar(im, ax=axes, shrink=0.6, label="extra attention on labels equal to the correct answer")
    fig.savefig(OUT / "attention_match_excess.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for axis, name, _ in RULES:
        ax.plot(range(L), lens[axis], color=COLOR[GROUP[axis]], lw=2); ax.text(L - 0.6, lens[axis][-1], name, fontsize=8, va="center")
    ax.axhline(0.5, color="#d9dce3", lw=1); ax.set_xlabel("Layer the answer is decoded from"); ax.set_ylabel("Decoded answer equals shown label")
    ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(0, L + 5)
    fig.tight_layout(); fig.savefig(OUT / "decode_by_layer.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--analyse_only", action="store_true")
    a = ap.parse_args()
    if not a.analyse_only:
        collect(a)
    analyse()
