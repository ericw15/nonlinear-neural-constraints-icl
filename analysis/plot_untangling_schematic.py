#!/usr/bin/env python3
"""
Progressive untangling of neural representations through layers.

Classical DiCarlo & Cox hypothesis: object manifolds progressively
untangle through the ventral visual stream / deep network layers.

Two-row layout:
  Top:    representation grids → F₁() → grid → F₂() → grid
  Bottom: tangled manifold → partial → untangled manifold
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.spatial import Delaunay
from configs.settings import RESULTS_ROOT

np.random.seed(42)

# ─── Colors ───────────────────────────────────────────────────────────
BLUE       = '#5B9BD5'
ORANGE     = '#ED7D31'
BLUE_RGBA  = np.array(mcolors.to_rgba(BLUE, alpha=0.50))
ORANGE_RGBA = np.array(mcolors.to_rgba(ORANGE, alpha=0.50))
AX_CLR     = '#555555'
GRID_BG    = '#F0F4F8'
GRID_EDGE  = '#B0BEC5'
ARROW_CLR  = '#444444'

# ─── Style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 11,
    'savefig.facecolor': 'white',
})


# ═══════════════════════════════════════════════════════════════════════
#  MANIFOLD HELPERS
# ═══════════════════════════════════════════════════════════════════════

def surf_tangled_A(x, y):
    return (0.7 * np.sin(1.4 * x) * np.cos(1.0 * y)
            + 0.4 * np.cos(0.6 * x) * np.sin(1.8 * y))

def surf_tangled_B(x, y):
    return (0.7 * np.cos(1.4 * x) * np.sin(1.0 * y)
            + 0.4 * np.sin(0.6 * x) * np.cos(1.8 * y))

def make_poly_verts(u, v, z, tris):
    return np.stack([
        np.column_stack([u[tris[:, k]], v[tris[:, k]], z[tris[:, k]]])
        for k in range(3)
    ], axis=1)

def shade_facecolors(verts, base_rgba, light_dir=np.array([0.3, -0.5, 0.8])):
    light_dir = light_dir / np.linalg.norm(light_dir)
    v0 = verts[:, 1] - verts[:, 0]
    v1 = verts[:, 2] - verts[:, 0]
    normals = np.cross(v0, v1)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normals /= norms
    intensity = np.abs(normals @ light_dir)
    intensity = 0.55 + 0.45 * intensity
    colors = np.tile(base_rgba, (len(verts), 1))
    colors[:, :3] *= intensity[:, None]
    colors[:, :3] = np.clip(colors[:, :3], 0, 1)
    return colors

def draw_coord_axes(ax, origin, length=0.55):
    x0, y0, z0 = origin
    for dx, dy, dz in [(length, 0, 0), (0, length, 0), (0, 0, length)]:
        ax.quiver(x0, y0, z0, dx, dy, dz, color=AX_CLR,
                  arrow_length_ratio=0.18, linewidth=1.0)

def style_ax(ax, elev=25, azim=-50):
    lim = 2.2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 0.8, lim * 0.8)
    ax.set_zlim(-lim, lim)
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([1.2, 0.9, 0.8])

def scatter_pts(ax, U, V, Z, color, n=22):
    idx = np.random.choice(U.size, n, replace=False)
    ax.scatter(U.flat[idx], V.flat[idx], Z.flat[idx],
               c=color, s=22, alpha=0.9, edgecolors='white',
               linewidth=0.5, zorder=10, depthshade=False)


# ═══════════════════════════════════════════════════════════════════════
#  FIGURE
# ═══════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(14, 7.5))

# ─── Column centres (in figure fraction) ─────────────────────────────
cx = [0.155, 0.50, 0.845]          # three stages
tx = [0.328, 0.672]                # two transformation boxes

# ══════════════════════════════════════════════════════════════════════
#  TOP ROW: representation grids + pipeline arrows + F() boxes
# ══════════════════════════════════════════════════════════════════════

# --- Representation grids (small inset 2D axes) ----------------------
grid_w, grid_h = 0.075, 0.14       # fraction of figure
grid_y = 0.65                       # bottom edge

n_dots_per_grid = 64
grid_nx, grid_ny = 8, 8

for i, gx in enumerate(cx):
    ax_g = fig.add_axes([gx - grid_w / 2, grid_y, grid_w, grid_h])

    # Grid dot positions (regular lattice with slight jitter)
    gx_pts = np.repeat(np.linspace(0.1, 0.9, grid_nx), grid_ny)
    gy_pts = np.tile(np.linspace(0.1, 0.9, grid_ny), grid_nx)
    gx_pts += 0.015 * np.random.randn(len(gx_pts))
    gy_pts += 0.015 * np.random.randn(len(gy_pts))

    # Dot colours depend on stage
    if i == 0:
        # Input / retina: random mix
        cols = np.random.choice([BLUE, ORANGE], len(gx_pts))
    elif i == 1:
        # Intermediate: partial organisation (soft boundary)
        noise = 0.18 * np.random.randn(len(gx_pts))
        cols = np.where(gy_pts + noise > 0.5, BLUE, ORANGE)
    else:
        # Output / IT: cleanly separated
        cols = np.where(gy_pts > 0.5, BLUE, ORANGE)

    ax_g.scatter(gx_pts, gy_pts, c=cols, s=14, alpha=0.8, edgecolors='none')

    # Rounded border
    for spine in ax_g.spines.values():
        spine.set_visible(False)
    ax_g.set_xticks([])
    ax_g.set_yticks([])
    ax_g.set_xlim(-0.02, 1.02)
    ax_g.set_ylim(-0.02, 1.02)
    # Background rectangle
    rect = FancyBboxPatch((-0.02, -0.02), 1.04, 1.04,
                          boxstyle='round,pad=0.04',
                          facecolor=GRID_BG, edgecolor=GRID_EDGE,
                          linewidth=1.2, transform=ax_g.transAxes,
                          clip_on=False, zorder=-1)
    ax_g.add_patch(rect)

# --- Labels above each grid ------------------------------------------
labels_top = [
    'Pixels /\nRetina',
    'Intermediate\nlayer',
    'Final hidden layer /\nIT cortex',
]
for x, lab in zip(cx, labels_top):
    fig.text(x, grid_y + grid_h + 0.02, lab,
             ha='center', va='bottom', fontsize=12,
             fontweight='bold', fontfamily='sans-serif')

# --- Transformation boxes (F₁, F₂) -----------------------------------
# Overlay axes for 2D annotations
ax_ov = fig.add_axes([0, 0, 1, 1], facecolor='none')
ax_ov.set_xlim(0, 1)
ax_ov.set_ylim(0, 1)
ax_ov.axis('off')

box_w, box_h = 0.055, 0.06
box_y_c = grid_y + grid_h / 2      # vertically centred on grids
box_labels = [r'$F_1(\;)$', r'$F_2(\;)$']

for bx, blab in zip(tx, box_labels):
    rect = FancyBboxPatch((bx - box_w / 2, box_y_c - box_h / 2),
                          box_w, box_h,
                          boxstyle='round,pad=0.012',
                          facecolor='white', edgecolor='black',
                          linewidth=1.4)
    ax_ov.add_patch(rect)
    ax_ov.text(bx, box_y_c, blab, ha='center', va='center', fontsize=12)

# --- Arrows connecting grids ↔ boxes ----------------------------------
arrow_kw = dict(arrowstyle='->', color=ARROW_CLR, lw=1.8, mutation_scale=14)

# Grid 1 → F1
ax_ov.annotate('', xy=(tx[0] - box_w / 2 - 0.005, box_y_c),
               xytext=(cx[0] + grid_w / 2 + 0.01, box_y_c),
               arrowprops=arrow_kw)
# F1 → Grid 2
ax_ov.annotate('', xy=(cx[1] - grid_w / 2 - 0.01, box_y_c),
               xytext=(tx[0] + box_w / 2 + 0.005, box_y_c),
               arrowprops=arrow_kw)
# Grid 2 → F2
ax_ov.annotate('', xy=(tx[1] - box_w / 2 - 0.005, box_y_c),
               xytext=(cx[1] + grid_w / 2 + 0.01, box_y_c),
               arrowprops=arrow_kw)
# F2 → Grid 3
ax_ov.annotate('', xy=(cx[2] - grid_w / 2 - 0.01, box_y_c),
               xytext=(tx[1] + box_w / 2 + 0.005, box_y_c),
               arrowprops=arrow_kw)


# ══════════════════════════════════════════════════════════════════════
#  BOTTOM ROW: 3D manifold visualisations
# ══════════════════════════════════════════════════════════════════════

manifold_y = 0.01
manifold_h = 0.56
manifold_w = 0.31
manifold_positions = [
    [cx[0] - manifold_w / 2, manifold_y, manifold_w, manifold_h],
    [cx[1] - manifold_w / 2, manifold_y, manifold_w, manifold_h],
    [cx[2] - manifold_w / 2, manifold_y, manifold_w, manifold_h],
]

# --- Grid for panel 3 (flat) ------------------------------------------
N = 60
u_grid = np.linspace(-1.8, 1.8, N)
v_grid = np.linspace(-1.4, 1.4, N)
U, V = np.meshgrid(u_grid, v_grid)

# Panel 3: perfectly flat — no noise
Z1_flat = np.ones_like(U) * 1.1
Z2_flat = np.ones_like(U) * -1.1

# --- Partially-crossing surfaces for panel 2 -------------------------
# Amplitude > offset → surfaces cross in some regions
def surf_partial_A(x, y):
    return 0.55 * np.sin(0.6 * x) * np.cos(0.45 * y) + 0.35

def surf_partial_B(x, y):
    return -0.55 * np.cos(0.6 * x + 0.4) * np.sin(0.45 * y) - 0.35

# --- Triangulated domain for panel 1 ---------------------------------
n_pts = 3500
theta_pts = np.random.uniform(0, 2 * np.pi, n_pts)
r_pts = np.sqrt(np.random.uniform(0, 1, n_pts))
u_t = 1.7 * r_pts * np.cos(theta_pts)
v_t = 1.35 * r_pts * np.sin(theta_pts)

tri = Delaunay(np.column_stack([u_t, v_t]))
triangles = tri.simplices

edge_lengths = np.array([
    np.sqrt((u_t[triangles[:, i]] - u_t[triangles[:, j]])**2 +
            (v_t[triangles[:, i]] - v_t[triangles[:, j]])**2)
    for i, j in [(0, 1), (1, 2), (2, 0)]
])
max_edge = edge_lengths.max(axis=0)
triangles = triangles[max_edge < np.percentile(max_edge, 97)]

z1_t = surf_tangled_A(u_t, v_t)
z2_t = surf_tangled_B(u_t, v_t)

# --- Panel 1: Tangled ------------------------------------------------
ax1 = fig.add_axes(manifold_positions[0], projection='3d')

verts_blue   = make_poly_verts(u_t, v_t, z1_t, triangles)
verts_orange = make_poly_verts(u_t, v_t, z2_t, triangles)
colors_blue   = shade_facecolors(verts_blue, BLUE_RGBA)
colors_orange = shade_facecolors(verts_orange, ORANGE_RGBA)

all_verts  = np.concatenate([verts_blue, verts_orange], axis=0)
all_colors = np.concatenate([colors_blue, colors_orange], axis=0)

poly = Poly3DCollection(all_verts, facecolors=all_colors,
                        edgecolors=all_colors, linewidths=0.1)
ax1.add_collection3d(poly)

for z_arr, col in [(z1_t, BLUE), (z2_t, ORANGE)]:
    idx = np.random.choice(len(u_t), 18, replace=False)
    ax1.scatter(u_t[idx], v_t[idx], z_arr[idx], c=col, s=26, alpha=0.95,
                edgecolors='white', linewidth=0.6, zorder=10, depthshade=False)

draw_coord_axes(ax1, (-2.1, -1.7, -2.1))
style_ax(ax1)

# Dimension labels
ax1.text(-2.1 + 0.7, -1.7, -2.3, r'$x_1$', fontsize=9, color=AX_CLR)
ax1.text(-2.1, -1.0, -2.3, r'$x_2$', fontsize=9, color=AX_CLR)
ax1.text(-2.3, -1.7, -1.4, r'$x_{N_0}$', fontsize=9, color=AX_CLR)

# --- Panel 2: Partially untangled (Poly3DCollection for crossing) ----
ax2 = fig.add_axes(manifold_positions[1], projection='3d')

# Reuse the same elliptical triangulated domain
z1_p = surf_partial_A(u_t, v_t)
z2_p = surf_partial_B(u_t, v_t)

verts_blue_p   = make_poly_verts(u_t, v_t, z1_p, triangles)
verts_orange_p = make_poly_verts(u_t, v_t, z2_p, triangles)
colors_blue_p   = shade_facecolors(verts_blue_p, BLUE_RGBA)
colors_orange_p = shade_facecolors(verts_orange_p, ORANGE_RGBA)

all_verts_p  = np.concatenate([verts_blue_p, verts_orange_p], axis=0)
all_colors_p = np.concatenate([colors_blue_p, colors_orange_p], axis=0)

poly_p = Poly3DCollection(all_verts_p, facecolors=all_colors_p,
                          edgecolors=all_colors_p, linewidths=0.1)
ax2.add_collection3d(poly_p)

for z_arr, col in [(z1_p, BLUE), (z2_p, ORANGE)]:
    idx = np.random.choice(len(u_t), 18, replace=False)
    ax2.scatter(u_t[idx], v_t[idx], z_arr[idx], c=col, s=24, alpha=0.95,
                edgecolors='white', linewidth=0.6, zorder=10, depthshade=False)

draw_coord_axes(ax2, (-2.1, -1.7, -2.1))
style_ax(ax2)

ax2.text(-2.1 + 0.7, -1.7, -2.3, r'$x_1$', fontsize=9, color=AX_CLR)
ax2.text(-2.1, -1.0, -2.3, r'$x_2$', fontsize=9, color=AX_CLR)
ax2.text(-2.3, -1.7, -1.4, r'$x_{N_1}$', fontsize=9, color=AX_CLR)

# --- Panel 3: Untangled (perfectly flat + clean grid) -----------------
ax3 = fig.add_axes(manifold_positions[2], projection='3d')

kw_surf = dict(alpha=0.45, shade=True, edgecolor='none', antialiased=True)
ax3.plot_surface(U, V, Z2_flat, color=ORANGE, **kw_surf)
ax3.plot_surface(U, V, Z1_flat, color=BLUE, **kw_surf)

# Clean grid on perfectly flat surfaces (no wiggling)
grid_stride = N // 8
ax3.plot_wireframe(U, V, Z1_flat, color=BLUE, alpha=0.25,
                   rstride=grid_stride, cstride=grid_stride, linewidth=0.4)
ax3.plot_wireframe(U, V, Z2_flat, color=ORANGE, alpha=0.25,
                   rstride=grid_stride, cstride=grid_stride, linewidth=0.4)

# Decision boundary
BU, BV = np.meshgrid(np.linspace(-1.8, 1.8, 5), np.linspace(-1.4, 1.4, 5))
ax3.plot_surface(BU, BV, np.zeros_like(BU), color='#AAAAAA', alpha=0.12,
                 edgecolor='#AAAAAA', linewidth=0.3)

scatter_pts(ax3, U, V, Z1_flat, BLUE)
scatter_pts(ax3, U, V, Z2_flat, ORANGE)
draw_coord_axes(ax3, (-2.1, -1.7, -2.1))
style_ax(ax3)

ax3.text(-2.1 + 0.7, -1.7, -2.3, r'$x_1$', fontsize=9, color=AX_CLR)
ax3.text(-2.1, -1.0, -2.3, r'$x_2$', fontsize=9, color=AX_CLR)
ax3.text(-2.3, -1.7, -1.4, r'$x_{N_2}$', fontsize=9, color=AX_CLR)

# --- Dashed lines connecting grids to manifolds ----------------------
for x in cx:
    ax_ov.plot([x, x], [grid_y - 0.005, manifold_y + manifold_h - 0.03],
               color='#BBBBBB', linestyle='--', linewidth=0.8, zorder=-1)

# --- Arrows between bottom panels ------------------------------------
arrow_y_bottom = manifold_y + manifold_h * 0.52
for x1, x2 in [(cx[0] + manifold_w / 2, cx[1] - manifold_w / 2),
                (cx[1] + manifold_w / 2, cx[2] - manifold_w / 2)]:
    ax_ov.annotate('', xy=(x2 + 0.005, arrow_y_bottom),
                   xytext=(x1 - 0.005, arrow_y_bottom),
                   arrowprops=dict(arrowstyle='->', color=ARROW_CLR,
                                   lw=2.0, mutation_scale=16))

# ─── Save ─────────────────────────────────────────────────────────────
path = RESULTS_ROOT / 'untangling_layers.png'
fig.savefig(path, dpi=300, bbox_inches='tight')
print(f'Saved: {path}')
plt.close()
print('Done!')
