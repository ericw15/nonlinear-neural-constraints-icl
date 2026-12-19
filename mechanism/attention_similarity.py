"""Does any attention head look back at earlier examples that resemble the current sentence?

A nearest-neighbor strategy needs a retrieval step: when answering for sentence q, attend to earlier examples whose
sentences are similar to q (and read their labels). Using the attention saved by mechanism.attention_patterns
(from the answering position to every earlier example's sentence tokens and label token), this measures, per head,
the correlation between attention to an earlier example and the similarity of that example's sentence to the
current one. Similarity is the cosine between the two sentences' centered activity (each sentence alone) at
layer 8, 16 or 24. The usual fall-off of attention with distance in the prompt is removed first.

For sliding-window layers only examples inside the window are compared.

Run from the repo root as a Slurm job:  .venv/bin/python -m mechanism.attention_similarity
"""
import numpy as np
import pandas as pd
from joblib import load

from mechanism.common import DISPLAY, OUT, PREP, RULES, sample_run, score_table

SIM_LAYERS = (8, 16, 24)
WINDOW_LAG = 25          # examples that are safely inside a 1,024-token sliding window


def lag_residual(a, lag, valid):
    """log attention with the mean for each prompt distance removed. a (P, Q, n); lag, valid (Q, n)."""
    y = np.log(a + 1e-6); flat_lag = np.broadcast_to(lag, y.shape)[..., :][np.broadcast_to(valid, y.shape)]
    vals = y[np.broadcast_to(valid, y.shape)]
    mean_by_lag = np.bincount(flat_lag, weights=vals) / np.maximum(np.bincount(flat_lag), 1)
    return y - mean_by_lag[np.clip(lag, 0, len(mean_by_lag) - 1)][None]


def within_query_corr(y, x, valid):
    """Mean over queries of the correlation between y and x across the valid earlier examples. y, x (P, Q, n)."""
    v = np.broadcast_to(valid, y.shape).astype(np.float32); cnt = v.sum(-1, keepdims=True)
    ym = (y * v).sum(-1, keepdims=True) / cnt; xm = (x * v).sum(-1, keepdims=True) / cnt
    yc, xc = (y - ym) * v, (x - xm) * v
    den = np.sqrt((yc ** 2).sum(-1) * (xc ** 2).sum(-1))
    r = (yc * xc).sum(-1) / np.where(den > 0, den, np.nan)
    return float(np.nanmean(r))


def main():
    X = load(PREP / "hidden_mean_data_Xy.pkl")["test"]["X"]
    X = {m: np.asarray(X[m].float().numpy(), dtype=np.float32) for m in SIM_LAYERS}
    for m in SIM_LAYERS:
        X[m] = X[m] - X[m].mean(0); X[m] /= np.linalg.norm(X[m], axis=1, keepdims=True) + 1e-8
    rows = []
    for axis, name, _ in RULES:
        d = np.load(OUT / "attention" / f"{axis}.npz")
        lab, sent = d["lab"].astype(np.float32), d["sent"].astype(np.float32)      # (P, L, H, Q, n)
        P, L, H, Q, n = lab.shape; is_global = d["layer_types"] == "full_attention"
        tab = score_table(axis); pos = {idx: i for i, idx in enumerate(tab.index)}
        order = np.stack([[pos[i] for i in sample_run(tab, int(r), n).index] for r in d["run"]])   # (P, n) sentence rows
        q_idx = np.arange(n - Q, n); lag = q_idx[:, None] - np.arange(n)[None, :]                  # (Q, n)
        sims = {m: np.einsum("pqd,pnd->pqn", X[m][order[:, q_idx]], X[m][order]) for m in SIM_LAYERS}
        for l in range(L):
            valid = (lag >= 1) if is_global[l] else ((lag >= 1) & (lag <= WINDOW_LAG))
            for h in range(H):
                ys = lag_residual(sent[:, l, h], lag, valid); yl = lag_residual(lab[:, l, h], lag, valid)
                row = dict(axis=axis, rule=name, layer=l, head=h, global_layer=bool(is_global[l]))
                for m in SIM_LAYERS:
                    row[f"sentence_attn_sim{m}"] = within_query_corr(ys, sims[m], valid)
                    row[f"label_attn_sim{m}"] = within_query_corr(yl, sims[m], valid)
                rows.append(row)
        print(f"done {name}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "attention_similarity.csv", index=False)
    cols = [c for c in df.columns if "_sim" in c]
    mean = df.groupby(["layer", "head", "global_layer"])[cols].mean().reset_index()     # similarity does not depend on the rule: average the six
    mean.to_csv(OUT / "attention_similarity_heads.csv", index=False)
    print("\nCorrelation of attention with sentence similarity, over all 272 heads (mean of the six rules)")
    print(mean[cols].describe().loc[["mean", "50%", "max", "min"]].round(3).to_string())
    for c in ("sentence_attn_sim16", "label_attn_sim16"):
        print(f"\nTop 12 heads by {c}:\n", mean.sort_values(c, ascending=False).head(12)[["layer", "head", "global_layer"] + cols].round(3).to_string(index=False))
    per_rule = df.groupby("rule")[cols].max()
    print("\nLargest value over heads, per rule (should be alike if retrieval ignores the labels):\n", per_rule.round(3).to_string())
    top = [tuple(h) for h in __import__("json").load(open(OUT / "head_ranking.json"))["heads"][:6]]
    lr = mean.set_index(["layer", "head"]).loc[top, cols]
    print("\nThe six label-reading heads from the attention experiment:\n", lr.round(3).to_string(), flush=True)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 7.2), sharey=True)
    vmax = float(np.abs(mean[["sentence_attn_sim16", "label_attn_sim16"]].to_numpy()).max())
    for ax, c, title in zip(axes, ("sentence_attn_sim16", "label_attn_sim16"), ("attention to earlier sentences", "attention to earlier labels")):
        im = ax.imshow(mean.pivot(index="layer", columns="head", values=c).values, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        ax.set_title(title, fontsize=10); ax.set_xlabel("head")
    axes[0].set_ylabel("layer"); fig.colorbar(im, ax=axes, shrink=0.6, label="correlation with sentence similarity (layer 16)")
    fig.savefig(OUT / "attention_similarity.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
