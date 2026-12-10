"""At which layer does manifold capacity start to predict in-context accuracy across rules?

Reads the stage-2 scores and the per-example GLUE tables (glue_per_icl_example_*_target*.csv); label layers are kept separate.
Writes figures and layer_propagation.json to <experiment dir>/layer_propagation/.
Run from the repo root:  .venv/bin/python analysis/layer_propagation.py --glue-dir <folder with the GLUE tables>"""
import argparse
import numpy as np, pandas as pd, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
EXP = Path("results/OpenPipe_gemma-3-4b-it-text-only-OpenPipe_gemma-3-4b-it-text-only/commonsense")
ap = argparse.ArgumentParser(); ap.add_argument("--glue-dir", type=Path, default=EXP / "geometry")
GLUE = ap.parse_args().glue_dir
OUT = EXP / "layer_propagation"; OUT.mkdir(exist_ok=True)
INK, MUTED, GRID = "#1d2433", "#5b6475", "#d9dce3"; STRAIGHT, TANGLED = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
T = [("lr","LR","LR","s"),("pcascore_pc1","PC1","PC1","s"),("pcascore_pc2","PC2","PC2","s"),("pcascore_pc4","PC4","PC4","s"),
     ("pcascore_pc8","PC8","PC8","s"),("pcascore_pc32","PC32","PC32","s"),("pcascore_pc128","PC128","PC128","s"),("pcascore_pc512","PC512","PC512","s"),
     ("diag_pc1_pc2_a45","DIAG_PC1_PC2_a45","Diagonal 45°","s"),("diag_pc1_pc2_a135","DIAG_PC1_PC2_a135","Diagonal 135°","s"),
     ("band_pc1","BAND_PC1","Band on PC1","t"),("band_pc2","BAND_PC2","Band on PC2","t"),("radial_pc1_pc2","RADIAL_PC1_PC2","Radial","t"),("xor_pc1_pc2","XOR_PC1_PC2","XOR","t")]
names = [t[2] for t in T]; M = ["glue_capacity", "glue_dimension", "glue_radius"]
meta = np.load(EXP / "metadata.npz"); TL = [int(v) for v in meta["target_layers"]]; RL = [int(v) for v in meta["record_layers"]]
LATE, EARLY = (400, 500), (1, 10)
GL = [t for t in TL if t != 0]   # label layer 0 has no GLUE tables for the 8 paper axes

acc = {}   # acc[name] -> (label layer, example) accuracy vs shown label, mean over runs and flips
G = {}     # G[name] -> all GLUE rows (all label layers)
for f, g, name, _ in T:
    z = np.load(EXP / f"scores_{f}.npz")
    acc[name] = (z["all_example_est_probs"].argmax(-1) == z["label_scores"]).astype(float).mean((0, 1))
    G[name] = pd.concat([pd.read_csv(GLUE / f"glue_per_icl_example_{g}_target{t}.csv") for t in GL])

def geo(name, tl, rl, win, m):
    d = G[name]; d = d[(d.target_layer == tl) & (d.record_layer == rl) & (d.n_examples >= win[0]) & (d.n_examples <= win[1])]; return float(d[m].mean())
def late_acc(name, tl): return float(acc[name][TL.index(tl), -100:].mean())

rng = np.random.default_rng(0)
def r_ci(x, y, n=4000):
    x, y = np.asarray(x), np.asarray(y); r = np.corrcoef(x, y)[0, 1]; idx = rng.integers(0, len(x), (n, len(x)))
    b = [np.corrcoef(x[i], y[i])[0, 1] for i in idx if np.std(x[i]) > 0 and np.std(y[i]) > 0]
    return round(float(r), 2), round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)

res = {"accuracy_late": {n: {tl: round(late_acc(n, tl), 3) for tl in TL} for n in names}, "r": {}, "capacity_late": {}, "capacity_early": {}, "quality": {}}
for m in M:
    res["r"][m] = {}
    for tl in GL:
        y = [late_acc(n, tl) for n in names]
        res["r"][m][tl] = {rl: r_ci([geo(n, tl, rl, LATE, m) for n in names], y) for rl in RL}
    # pooled over label layers 8-33 (z-scoring nothing: each rule's mean over label layers, as on the slide)
    tls = [t for t in TL if t != 0]; y = [np.mean([late_acc(n, t) for t in tls]) for n in names]
    res["r"][m]["mean8-33"] = {rl: r_ci([np.mean([geo(n, t, rl, LATE, m) for t in tls]) for n in names], y) for rl in RL}
for tl in GL:
    res["capacity_late"][tl] = {n: {rl: round(geo(n, tl, rl, LATE, "glue_capacity"), 4) for rl in RL} for n in names}
    res["capacity_early"][tl] = {n: {rl: round(geo(n, tl, rl, EARLY, "glue_capacity"), 4) for rl in RL} for n in names}
allg = pd.concat(G.values())
res["quality"] = {int(rl): {"nan_capacity": int(d.glue_capacity.isna().sum()), "jittered": float(d.glue_jittered.mean()), "rows": len(d),
                            "cap_min": float(d.glue_capacity.min()), "cap_max": float(d.glue_capacity.max())} for rl, d in allg.groupby("record_layer")}
json.dump(res, open(OUT / "layer_propagation.json", "w"), indent=1)

# print compact tables
for m in M:
    print(f"\nr({m} late, accuracy late) across {len(names)} rules; rows = label layer, cols = recorded layer {RL}; [95% bootstrap]")
    for k, row in res["r"][m].items(): print(f"  label {str(k):>8}: " + "  ".join(f"{v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}]" for v in row.values()))
print("\nquality by recorded layer:", json.dumps(res["quality"], indent=1))
for tl in (16,):
    print(f"\nlabel layer {tl}: capacity early(1-10) -> late(400-500) per recorded layer {RL}; accuracy")
    for n in names: print(f"  {n:14s} " + "  ".join(f"{res['capacity_early'][tl][n][rl]:.3f}->{res['capacity_late'][tl][n][rl]:.3f}" for rl in RL) + f"   acc {late_acc(n, tl):.3f}")

# Figure 1: r vs recorded layer, one line per label layer
fig, ax = plt.subplots(figsize=(8.5, 5.4)); cols = {8: "#9db7dd", 16: STRAIGHT, 24: "#1b4f99", 33: "#0d2a55"}
for tl in (8, 16, 24, 33):
    row = res["r"]["glue_capacity"][tl]; r = [row[rl][0] for rl in RL]
    ax.plot(RL, r, "-o", color=cols[tl], lw=3 if tl == 16 else 1.8, label=f"rule drawn at layer {tl}")
    if tl == 16: ax.fill_between(RL, [row[rl][1] for rl in RL], [row[rl][2] for rl in RL], color=STRAIGHT, alpha=0.15, lw=0)
ax.axhline(0, color=GRID, lw=1); ax.set_xticks(RL); ax.set_ylim(-1.05, 1.05); ax.set_xlabel("Layer where capacity is measured")
ax.set_ylabel("Correlation of capacity with accuracy\n(across 14 rules)"); ax.legend(frameon=False, fontsize=12, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig_layer_r_capacity.png"); plt.close(fig)

# Figure 2: capacity vs examples per recorded layer, label layer 16
def smooth(v, k=9): return np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
fig, axes = plt.subplots(1, len(RL), figsize=(4.0 * len(RL), 4.6), sharey=True)
for ax, rl in zip(axes, RL):
    for f, g, name, grp in T:
        d = G[name]; d = d[(d.target_layer == 16) & (d.record_layer == rl)].sort_values("n_examples")
        ax.plot(d.n_examples, smooth(d.glue_capacity.values), color=STRAIGHT if grp == "s" else TANGLED, lw=1.6, alpha=0.85)
    ax.set_title(f"measured at layer {rl}", fontsize=14); ax.set_xlabel("Examples shown"); ax.grid(axis="y", color=GRID, lw=0.6)
axes[0].set_ylabel("Capacity (rule drawn at layer 16)")
axes[0].plot([], [], color=STRAIGHT, lw=2, label="straight-line rules"); axes[0].plot([], [], color=TANGLED, lw=2, label="band / radial / XOR"); axes[0].legend(frameon=False, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "fig_layer_capacity_curves_label16.png"); plt.close(fig)

# Figure 3: capacity vs accuracy scatter per recorded layer, label layer 16
fig, axes = plt.subplots(1, len(RL), figsize=(4.0 * len(RL), 4.4), sharey=True)
for ax, rl in zip(axes, RL):
    for f, g, name, grp in T:
        ax.scatter(geo(name, 16, rl, LATE, "glue_capacity"), late_acc(name, 16), color=STRAIGHT if grp == "s" else TANGLED, s=55, zorder=3)
    r = res["r"]["glue_capacity"][16][rl]; ax.set_title(f"layer {rl}:  r = {r[0]:+.2f}", fontsize=14); ax.set_xlabel("Capacity"); ax.grid(color=GRID, lw=0.6)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
axes[0].set_ylabel("Accuracy (examples 401-500)")
fig.tight_layout(); fig.savefig(OUT / "fig_layer_scatter_label16.png"); plt.close(fig)
print("\nwrote figures to", OUT)
