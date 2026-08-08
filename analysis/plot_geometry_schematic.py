"""
Generate schematic figure for manifold geometry concepts:
  Capacity (α), Radius (R), Dimensionality (D)

Layout: 2 rows × 3 columns
  Top row:    Before ICL — low α, large R, high D (hard to classify)
  Bottom row: After ICL  — high α, small R, low D (easy to classify)
  Arrows between rows labeled "ICL"
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib import rcParams
from configs.settings import RESULTS_ROOT

# ── Style ──────────────────────────────────────────────────────
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
rcParams['mathtext.fontset'] = 'dejavusans'

np.random.seed(42)

# Colorblind-friendly (Okabe-Ito)
C1 = '#D55E00'   # vermillion – class A
C2 = '#0072B2'   # blue       – class B
C_ICL = '#009E73' # green     – ICL arrow

N   = 120   # points per class
S   = 14    # marker size
A   = 0.35  # marker alpha
LIM = 3.2   # axis limits

def clean(ax):
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect('equal')
    ax.axis('off')

fig, axes = plt.subplots(2, 3, figsize=(6, 4))
plt.subplots_adjust(hspace=0.2, wspace=0)

# ════════════════════════════════════════════════════════════════
# Column 0 — CAPACITY
# ════════════════════════════════════════════════════════════════

# Top: Low capacity — compact sub-clusters, interleaved (separable but not linearly)
ax = axes[0, 0]
# 3 sub-clusters per class in zigzag: classes alternate sides at each row
cap_c1 = np.array([(-1.1, 1.3), ( 0.7, 0.1), (-0.7, -1.3)])
cap_c2 = np.array([( 0.9, 1.1), (-0.5, -0.2), ( 0.9, -1.1)])
cap_std = 0.45
n_per = N // 3
x1 = np.vstack([np.random.randn(n_per, 2) * cap_std + c for c in cap_c1])
x2 = np.vstack([np.random.randn(n_per, 2) * cap_std + c for c in cap_c2])
ax.scatter(x1[:, 0], x1[:, 1], c=C1, s=S, alpha=A, edgecolors='none')
ax.scatter(x2[:, 0], x2[:, 1], c=C2, s=S, alpha=A, edgecolors='none')
# Failed linear separator
ax.plot([-2.5, 2.5], [-2.5, 2.5], '--', color='black', linewidth=1.2, alpha=0.5)
ax.set_title('Capacity', fontsize=11, fontweight='bold', pad=8)
ax.text(0, -3, 'low capacity', ha='center', fontsize=9, color='grey', style='italic')
clean(ax)

# Bottom: High capacity — top structure "stretched open", each cluster repelled outward
ax = axes[1, 0]
bot_c1 = np.array([(-2.1, 1.5), (-0.6, -0.3), (-1.5, -1.6)])
bot_c2 = np.array([( 2.0, 0.8), ( 0.8,  0.3), ( 1.7, -0.9)])
x1 = np.vstack([np.random.randn(n_per, 2) * cap_std + c for c in bot_c1])
x2 = np.vstack([np.random.randn(n_per, 2) * cap_std + c for c in bot_c2])
ax.scatter(x1[:, 0], x1[:, 1], c=C1, s=S, alpha=A, edgecolors='none')
ax.scatter(x2[:, 0], x2[:, 1], c=C2, s=S, alpha=A, edgecolors='none')
# Slightly tilted linear separator
ax.plot([-0.1, 0.2], [-2.5, 2.5], '--', color='black', linewidth=1.2, alpha=0.5)
ax.text(0, -2.8, 'high capacity', ha='center', fontsize=9, color='grey', style='italic')
clean(ax)

# ════════════════════════════════════════════════════════════════
# Column 1 — RADIUS
# ════════════════════════════════════════════════════════════════

# Top: Large radius
ax = axes[0, 1]
x1 = np.random.randn(N, 2) * 1.0 + np.array([-1.3, 0])
x2 = np.random.randn(N, 2) * 1.0 + np.array([ 1.3, 0])
ax.scatter(x1[:, 0], x1[:, 1], c=C1, s=S, alpha=A, edgecolors='none')
ax.scatter(x2[:, 0], x2[:, 1], c=C2, s=S, alpha=A, edgecolors='none')
# Radius annotation — dashed circles
r_big = 2.0
ax.add_patch(Circle((-1.3, 0), r_big, fill=False, ls='--', color=C1, alpha=0.8, lw=1.25))
ax.add_patch(Circle(( 1.3, 0), r_big, fill=False, ls='--', color=C2, alpha=0.8, lw=1.25))
# Radius arrow
ax.annotate('', xy=(-1.3 + r_big, 0), xytext=(-1.3, 0),
            arrowprops=dict(arrowstyle='->', color=C1, lw=1.8))
ax.text(-1.3 + r_big/2, 0.35, '$R$', fontsize=12, color=C1, fontweight='bold', ha='center')
ax.set_title('Radius', fontsize=11, fontweight='bold', pad=8)
ax.text(0, -3, 'large radius', ha='center', fontsize=9, color='grey', style='italic')
clean(ax)

# Bottom: Small radius
ax = axes[1, 1]
x1 = np.random.randn(N, 2) * 0.35 + np.array([-1.3, 0])
x2 = np.random.randn(N, 2) * 0.35 + np.array([ 1.3, 0])
ax.scatter(x1[:, 0], x1[:, 1], c=C1, s=S, alpha=A, edgecolors='none')
ax.scatter(x2[:, 0], x2[:, 1], c=C2, s=S, alpha=A, edgecolors='none')
r_small = 0.7
ax.add_patch(Circle((-1.3, 0), r_small, fill=False, ls='--', color=C1, alpha=0.8, lw=1.25))
ax.add_patch(Circle(( 1.3, 0), r_small, fill=False, ls='--', color=C2, alpha=0.8, lw=1.25))
ax.annotate('', xy=(-1.6 + r_small, 0), xytext=(-1.6, 0),
            arrowprops=dict(arrowstyle='->', color=C1, lw=1.8))
ax.text(-1.6 + r_small/2, 0.3, '$R$', fontsize=12, color=C1, fontweight='bold', ha='center')
ax.text(0, -2.8, 'small radius', ha='center', fontsize=9, color='grey', style='italic')
clean(ax)

# ════════════════════════════════════════════════════════════════
# Column 2 — DIMENSIONALITY
# ════════════════════════════════════════════════════════════════

# Top: High dimensionality (isotropic circles, both classes)
ax = axes[0, 2]
cov_hi = np.array([[1.1, 0], [0, 1.1]])
x1 = np.random.multivariate_normal([-1, 0], cov_hi, N)
x2 = np.random.multivariate_normal([ 1, 0], cov_hi, N)
ax.scatter(x1[:, 0], x1[:, 1], c=C1, s=S, alpha=A, edgecolors='none')
ax.scatter(x2[:, 0], x2[:, 1], c=C2, s=S, alpha=A, edgecolors='none')
ax.set_title('Dimensionality', fontsize=11, fontweight='bold', pad=8)
ax.text(0, -3, 'high dimensionality', ha='center', fontsize=9, color='grey', style='italic')
clean(ax)

# Bottom: Low dimensionality (two vertical ellipses, orange left, blue right)
ax = axes[1, 2]
cov_lo = np.array([[0.1, 0], [0, 0.8]])  # tall & narrow (vertical)
x1 = np.random.multivariate_normal([-1, 0], cov_lo, N)
x2 = np.random.multivariate_normal([ 1, 0], cov_lo, N)
ax.scatter(x1[:, 0], x1[:, 1], c=C1, s=S, alpha=A, edgecolors='none')
ax.scatter(x2[:, 0], x2[:, 1], c=C2, s=S, alpha=A, edgecolors='none')
ax.text(0, -2.8, 'low dimensionality', ha='center', fontsize=9, color='grey', style='italic')
clean(ax)

# ════════════════════════════════════════════════════════════════
# ICL arrows between rows
# ════════════════════════════════════════════════════════════════
for col in range(3):
    pos_top = axes[0, col].get_position()
    pos_bot = axes[1, col].get_position()
    mid_x = (pos_top.x0 + pos_top.x1) / 2
    y0 = pos_top.y0 - 0.005
    y1 = pos_bot.y1 + 0.005

    arrow = FancyArrowPatch(
        (mid_x, y0), (mid_x, y1),
        transform=fig.transFigure,
        arrowstyle='->, head_width=6, head_length=4',
        color=C_ICL, linewidth=2.0,
        mutation_scale=1,
    )
    fig.add_artist(arrow)
    fig.text(mid_x + 0.025, (y0 + y1) / 2, 'ICL',
             fontsize=10, color=C_ICL, fontweight='bold',
             ha='left', va='center', transform=fig.transFigure)

# ── Row labels ─────────────────────────────────────────────────
fig.text(0.06, 0.73, 'Before\nICL', fontsize=11, ha='center', va='center',
         fontweight='bold', color='#C0392B', transform=fig.transFigure,
         linespacing=1.4)
fig.text(0.06, 0.30, 'After\nICL', fontsize=11, ha='center', va='center',
         fontweight='bold', color=C_ICL, transform=fig.transFigure,
         linespacing=1.4)

out_path = RESULTS_ROOT / 'geometry_schematic.pdf'
fig.savefig(out_path, bbox_inches='tight', dpi=300)
print(f"Saved → {out_path}")
plt.close()
