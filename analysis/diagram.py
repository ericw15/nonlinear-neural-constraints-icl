"""Diagram generation for neurofeedback classification visualization."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from configs.settings import RESULTS_ROOT
from analysis.plotter import PLOT_PARAMS, set_mpl


def plot_nf_classification(save_path):
    np.random.seed(42)

    # Generate two clusters as tilted ellipses with overlap
    n_points = 120

    # Cluster 1: left side, tilted ellipse (tilted up-left), rounder (1.5:1 ratio)
    angle1 = np.radians(30)
    eigvals1 = np.array([1.2, 0.8]) * 0.8
    R1 = np.array([[np.cos(angle1), -np.sin(angle1)],
                   [np.sin(angle1), np.cos(angle1)]])
    cov1 = R1 @ np.diag(eigvals1) @ R1.T
    mean1 = np.array([-1.0, 0.0])
    cluster1 = np.random.multivariate_normal(mean1, cov1, n_points)

    # Cluster 2: right side, tilted ellipse (tilted up-right), more elongated (3:1 ratio)
    angle2 = np.radians(-30)
    eigvals2 = np.array([1, 0.6]) * 0.8
    R2 = np.array([[np.cos(angle2), -np.sin(angle2)],
                   [np.sin(angle2), np.cos(angle2)]])
    cov2 = R2 @ np.diag(eigvals2) @ R2.T
    mean2 = np.array([1.0, 0.0])
    cluster2 = np.random.multivariate_normal(mean2, cov2, n_points)

    # Line 1: LR optimal - vertical line (normal points right)
    theta1 = np.radians(0)
    normal1 = np.array([np.cos(theta1), np.sin(theta1)])
    bias1 = 0.0

    # Line 2: PC1 - 20 degrees shift from vertical
    theta2 = np.radians(-20)
    normal2 = np.array([np.cos(theta2), np.sin(theta2)])
    bias2 = 0.0

    # Line 3: PC512 - 80 degrees shift from vertical
    theta3 = np.radians(-80)
    normal3 = np.array([np.cos(theta3), np.sin(theta3)])
    bias3 = 0.0

    # Viridis position encodes target alignment.
    viridis = plt.cm.viridis
    lines = [
        (normal1, bias1, "Aligned target", viridis(1.0)),
        (normal2, bias2, "", viridis(0.5)),
        (normal3, bias3, "Unaligned target", viridis(0.0)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(6, 2.5))

    x_min, x_max = -3.5, 3.5
    y_min, y_max = -3, 3

    # Precompute: mesh grid and background from the most aligned classifier
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200)
    )
    grid_pts = np.c_[xx.ravel(), yy.ravel()]
    aligned_bg = ((grid_pts @ normal1 - bias1) > 0).reshape(xx.shape).astype(int)
    all_points = np.vstack([cluster1, cluster2])

    for ax, (normal, bias, title, line_color) in zip(axes, lines):
        # Background: semantic-aligned classifier's decision regions
        ax.contourf(xx, yy, aligned_bg, levels=[-0.5, 0.5, 1.5],
                    colors=['#3b82f6', '#ef4444'], alpha=0.2)

        # Points colored by decision line (arbitrary classification)
        pred = (all_points @ normal - bias) > 0
        ax.scatter(all_points[~pred, 0], all_points[~pred, 1], marker='s', s=30,
                   c='#2563eb', edgecolors='white', linewidth=0.5, alpha=0.8,
                   label='Class 0', zorder=3)
        ax.scatter(all_points[pred, 0], all_points[pred, 1], marker='o', s=30,
                   c='#dc2626', edgecolors='white', linewidth=0.5, alpha=0.8,
                   label='Class 1', zorder=3)

        # Draw separating line: n0*x + n1*y = bias
        x_line = np.linspace(x_min, x_max, 100)
        if abs(normal[1]) > 1e-6:
            y_line = (bias - normal[0] * x_line) / normal[1]
            mask = (y_line >= y_min) & (y_line <= y_max)
            ax.plot(x_line[mask], y_line[mask], color=line_color, linewidth=4, zorder=4)
        else:
            ax.axvline(x=bias / normal[0], color=line_color, linewidth=4, zorder=4)

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=13)
        ax.axis('off')
        if ax == axes[0]:
            ax.legend(loc='upper right', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, transparent=True, **PLOT_PARAMS)
    plt.close()


if __name__ == "__main__":
    set_mpl()
    plot_nf_classification(save_path=RESULTS_ROOT / "nf_classification_diagram.svg")
