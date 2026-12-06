"""Manifold geometry analysis for hidden-state representations.

Analyzes how manifold geometry changes when representations are split by
different labeling methods (LR vs PC axes).

Two types of analysis:
1. STATIC: Analyze geometry without neurofeedback ICL examples
2. ICL DYNAMICS: Track how geometry evolves as ICL examples are added
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
torch.set_float32_matmul_precision('high')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from joblib import load
from tqdm import trange

from analysis.manifold_snr import pairwise_manifold_snr
from analysis.manifold_analysis import manifold_analysis_fast as manifold_analysis, _resolve_device
from analysis.classifiers import load_clf_dispatch
from configs.settings import get_axis_file_names, get_axis_display_names, axis_display_name, axis_file_to_display, geometry_csv_name, glue_csv_name
from analysis.glue_metrics import glue_analysis, GLUE_KEYS
from configs.settings import get_prep_dir, get_experiment_dir, OVERWRITE
from analysis.plotter import PLOT_PARAMS, set_mpl, plot_line_with_band, legend_handles
from utils import load_exp_cfg, format_pvalue, ExperimentStore
from scipy.stats import pearsonr

PLOT_FORMAT = 'pdf'
GEOMETRY_METRICS = ['capacity_combined', 'radius_mean', 'dimension_mean', 'snr']
METRIC_TITLES = {
    'capacity_combined': 'Capacity', 'radius_mean': 'Radius',
    'dimension_mean': 'Dimension', 'snr': 'SNR', 'lr_accuracy': 'LR Accuracy',
}
XLABEL_MAP = {'layer': 'Layer', 'record_layer': 'Record Layer', 'n_examples': '# Examples'}


@torch.no_grad()
def batched_lr_accuracy(h_rl, labels_t, device, n_steps=1000, tol=1e-6,
                        C_values=(0.01, 0.1, 1.0), balanced=False,
                        h_val=None, y_val=None):
    """Train B × len(C_values) logistic regressors simultaneously on GPU.

    Tries multiple C values, picks best per position.
    h_rl: (N, B, D), labels_t: (N, B), returns: (B,) GPU accuracies.
    balanced: when True, weight gradient by n_tr/(2*n_class) per sample (sklearn 'balanced').
    h_val/y_val: optional explicit validation set. If provided, h_rl is used
    as full training set (no 75/25 split).
    """
    N, B, D = h_rl.shape

    if h_val is not None:
        h_tr, y_tr = h_rl, labels_t.float()
        y_val = y_val.float()
        n_tr = N
    else:
        n_tr = int(0.75 * N)
        h_tr, h_val = h_rl[:n_tr], h_rl[n_tr:]
        y_tr, y_val = labels_t[:n_tr].float(), labels_t[n_tr:].float()

    # Balanced class weights: w_class = n_tr / (2 * n_class) — matches sklearn 'balanced'
    if balanced:
        n_pos = y_tr.sum(dim=0)                                    # (B,)
        w_pos = n_tr / (2 * n_pos.clamp(min=1))                   # (B,)
        w_neg = n_tr / (2 * (n_tr - n_pos).clamp(min=1))          # (B,)
        sample_w = torch.where(y_tr == 1, w_pos, w_neg)           # (n_tr, B)

    n_C = len(C_values)
    C_t = torch.tensor(C_values, device=device).view(n_C, 1, 1)  # (n_C, 1, 1)

    # Train n_C copies per position: w is (n_C, B, D), b is (n_C, B)
    w = torch.zeros(n_C, B, D, device=device)
    b = torch.zeros(n_C, B, device=device)
    lr = 0.5

    for step in range(n_steps):
        z = torch.einsum('nbd,cbd->cnb', h_tr, w) + b[:, None, :]    # (n_C, n_tr, B)
        err = torch.sigmoid(z) - y_tr.unsqueeze(0)                    # (n_C, n_tr, B)
        if balanced:
            err = err * sample_w                                        # (n_C, n_tr, B)
        grad_w = torch.einsum('cnb,nbd->cbd', err, h_tr) / n_tr + w / C_t  # (n_C, B, D)
        grad_b = err.mean(dim=1)                                       # (n_C, B)
        w -= lr * grad_w
        b -= lr * grad_b

        if (step + 1) % 20 == 0:
            if grad_w.abs().max() < tol and grad_b.abs().max() < tol:
                break

    # Pick best C per position on validation set
    z_val = torch.einsum('nbd,cbd->cnb', h_val, w) + b[:, None, :]   # (n_C, n_val, B)
    accs = ((z_val > 0).float() == y_val.unsqueeze(0)).float().mean(dim=1)  # (n_C, B)
    best_c_idx = accs.argmax(dim=0)  # (B,)
    return accs[best_c_idx, torch.arange(B, device=device)]  # (B,)


def compute_manifold_geometry(X_class0, X_class1):
    """Compute capacity, radius, dimension for two class manifolds.

    Accepts GPU tensors (n_samples, D). Returns dict of GPU scalar tensors.
    """
    # manifold_analysis expects list of (D, n_samples) arrays
    X_tot = [X_class0.T, X_class1.T]
    capacities, radii, dimensions = manifold_analysis(X_tot)
    # harmonic mean for capacity (standard aggregation) — GPU tensor math
    combined_cap = torch.where(
        torch.all(capacities > 0),
        1.0 / torch.mean(1.0 / capacities),
        capacities.new_tensor(0.0))

    return {
        'capacity_0': capacities[0],
        'capacity_1': capacities[1],
        'capacity_combined': combined_cap,
        'radius_0': radii[0],
        'radius_1': radii[1],
        'radius_mean': radii.mean(),
        'dimension_0': dimensions[0],
        'dimension_1': dimensions[1],
        'dimension_mean': dimensions.mean(),
    }


def load_hidden_data(save_dir: Path, process_hidden_method: str):
    data_dict = load(save_dir / f"hidden_{process_hidden_method}_data_Xy.pkl")
    X = torch.cat([data_dict['train']['X'], data_dict['test']['X']], dim=1).float().numpy()
    y = np.concatenate([data_dict['train']['y'], data_dict['test']['y']])
    return X, y


@torch.no_grad()
def analyze_initial_geometry(X, y, pca_classifiers, pc_numbers, device=None):
    """GPU-accelerated initial geometry: single bulk transfer, batched LR, GPU-resident manifold.

    Avoids 40 sklearn fits + 40 numpy→GPU transfers by doing one bulk transfer up front
    and batching LR across layers/PCs simultaneously.
    """
    device = _resolve_device(device)
    n_layers, n_samples, D = X.shape
    n_pc = len(pc_numbers)
    pc_indices = [pc - 1 for pc in pc_numbers]

    # Phase A: single bulk GPU transfer
    X_t = torch.as_tensor(X, device=device, dtype=torch.float32)  # (n_layers, n_samples, D)
    y_t = torch.as_tensor(y, device=device, dtype=torch.float32)  # (n_samples,)

    # Phase B: batch LR accuracy for LR axis — all layers share same y, run simultaneously
    h_lr = X_t.permute(1, 0, 2).contiguous()       # (n_samples, n_layers, D)
    y_lr = y_t.unsqueeze(1).expand(-1, n_layers)    # (n_samples, n_layers)
    lr_acc_all = batched_lr_accuracy(h_lr, y_lr, device, balanced=True)  # (n_layers,)

    # Phase C: batch LR accuracy for PCA axes — per layer, all PCs at once
    pca_lr_accs = []    # list of (n_pc,) tensors, one per layer
    pca_masks = []      # (n_samples, n_pc) bool tensors — reused in phase D
    for layer_idx in range(n_layers):
        pca_clf = pca_classifiers[layer_idx]
        X_layer = X_t[layer_idx]  # (n_samples, D)

        # Compute PCA split labels for all PCs at once on GPU
        comps = torch.as_tensor(
            pca_clf.components_[pc_indices], device=device, dtype=torch.float32)  # (n_pc, D)
        mean = torch.as_tensor(pca_clf.pca_mean, device=device, dtype=torch.float32)
        scores = (X_layer - mean) @ comps.T           # (n_samples, n_pc)
        pc_pos_mask = scores >= 0                      # True = class 1
        pca_masks.append(pc_pos_mask)

        h_pc = X_layer.unsqueeze(1).expand(-1, n_pc, -1)  # (n_samples, n_pc, D)
        pca_lr_accs.append(
            batched_lr_accuracy(h_pc, pc_pos_mask.long(), device, balanced=True))

    # Phase D: manifold geometry + SNR — data already on GPU, no transfers
    mask_lr = y_t == 0  # (n_samples,)
    cap_lr, snr_lr, cap_pc, snr_pc = [], [], [], []
    for layer_idx in trange(n_layers, desc="Manifold geometry"):
        X_layer = X_t[layer_idx]

        # LR axis
        cap_lr.append(compute_manifold_geometry(X_layer[mask_lr], X_layer[~mask_lr]))
        snr_lr.append(pairwise_manifold_snr(X_layer[mask_lr], X_layer[~mask_lr]))

        # PCA axes
        pc_mask = pca_masks[layer_idx]  # (n_samples, n_pc)
        layer_cap, layer_snr = [], []
        for i in range(n_pc):
            m = pc_mask[:, i]
            layer_cap.append(compute_manifold_geometry(X_layer[~m], X_layer[m]))
            layer_snr.append(pairwise_manifold_snr(X_layer[~m], X_layer[m]))
        cap_pc.append(layer_cap)
        snr_pc.append(layer_snr)

    # Phase E: single CPU materialization — one .cpu() for LR accs, one pass of .item()
    lr_accs_cpu = lr_acc_all.cpu().numpy()
    pca_accs_cpu = [a.cpu().numpy() for a in pca_lr_accs]

    records = []
    for layer_idx in range(n_layers):
        row = {'layer': layer_idx, 'axis': 'LR', 'pc_number': -1,
               'lr_accuracy': float(lr_accs_cpu[layer_idx])}
        row.update({k: v.item() for k, v in cap_lr[layer_idx].items()})
        row.update({k: v.item() for k, v in snr_lr[layer_idx].items()})
        records.append(row)

        for i, pc in enumerate(pc_numbers):
            row = {'layer': layer_idx, 'axis': f'PC{pc}', 'pc_number': pc,
                   'lr_accuracy': float(pca_accs_cpu[layer_idx][i])}
            row.update({k: v.item() for k, v in cap_pc[layer_idx][i].items()})
            row.update({k: v.item() for k, v in snr_pc[layer_idx][i].items()})
            records.append(row)

    return pd.DataFrame.from_records(records)


def analyze_geometry_per_icl_example(all_hiddens, labels, target_layer, record_layers, save_indices) -> pd.DataFrame:
    """Track how manifold geometry evolves as ICL examples are added.

    all_hiddens: (n_exp, n_flip, n_saved, n_record_layers, hidden_size) float32 numpy.
    labels: (n_exp, n_flip, n_examples) — shown labels per flip condition.

    LR accuracy is computed per flip condition then averaged, since combining
    flip=0 and flip=1 creates an XOR label structure that's linearly inseparable.
    Geometry metrics use flattened (n_exp*n_flip) as before.
    """
    n_exp, n_flip, n_saved = all_hiddens.shape[:3]
    labels = labels[:, :, save_indices[:n_saved]]  # (n_exp, n_flip, n_saved)

    device = _resolve_device(None)
    records = []
    for rl_idx, record_layer in enumerate(record_layers):
        h_rl_4d = torch.as_tensor(
            np.ascontiguousarray(all_hiddens[:, :, :, rl_idx, :]),
            device=device, dtype=torch.float32)   # (n_exp, n_flip, n_saved, hidden_size)
        labels_4d = torch.as_tensor(labels, device=device)  # (n_exp, n_flip, n_saved)

        # Flatten for geometry metrics: (n_exp*n_flip, n_saved, ...)
        h_rl = h_rl_4d.reshape(-1, n_saved, h_rl_4d.shape[-1])
        labels_flat = labels_4d.reshape(-1, n_saved)

        # === LR accuracy: train on one flip, validate on the other, average both directions ===
        h0, h1 = h_rl_4d[:, 0, 1:], h_rl_4d[:, 1, 1:]  # each (n_exp, B, D)
        y0, y1 = labels_4d[:, 0, 1:], labels_4d[:, 1, 1:]
        C_icl = (0.001, 0.01, 0.1)
        lr_accs = (
            batched_lr_accuracy(h0, y0, device, C_values=C_icl, h_val=h1, y_val=y1) +
            batched_lr_accuracy(h1, y1, device, C_values=C_icl, h_val=h0, y_val=y0)
        ) / 2  # (B,)

        # === PER-POSITION: Manifold capacity + SNR (GPU tensors, no .item() sync) ===
        cap_results = []   # list of dicts of GPU scalar tensors
        snr_results = []
        for pos_idx in trange(1, n_saved, desc=f"Geometry tl={target_layer} rl={record_layer}", leave=False):
            X = h_rl[:, pos_idx]                        # (n_exp*n_flip, D)
            mask = labels_flat[:, pos_idx] == 0          # (n_exp*n_flip,)
            X0, X1 = X[mask], X[~mask]
            cap_results.append(compute_manifold_geometry(X0, X1))
            snr_results.append(pairwise_manifold_snr(X0, X1))

        # === SINGLE CPU TRANSFER: build DataFrame ===
        lr_accs_cpu = lr_accs.cpu().numpy()
        for i, pos_idx in enumerate(range(1, n_saved)):
            row = {'target_layer': target_layer, 'record_layer': int(record_layer),
                   'n_examples': int(save_indices[pos_idx]),
                   'lr_accuracy': float(lr_accs_cpu[i])}
            row.update({k: v.item() for k, v in cap_results[i].items()})
            row.update({k: v.item() for k, v in snr_results[i].items()})
            records.append(row)
        del h_rl_4d, labels_4d, h_rl, labels_flat  # free VRAM before next record_layer

    return pd.DataFrame.from_records(records)


def compute_icl_geometry_csvs(save_dir: Path, axes_file: list[str], overwrite: bool = False):
    """Compute per-(axis × target_layer) ICL geometry CSVs under save_dir/geometry/.

    Iterates over `axes_file` (e.g. ['lr', 'pcascore_pc1', ...]) and the target_layers
    recorded in the experiment metadata. Skips axes whose target CSVs all exist.
    """
    os.makedirs(save_dir / "geometry", exist_ok=True)
    store = ExperimentStore(save_dir)
    target_layers = store.target_layers.tolist()
    record_layers = store.record_layers
    save_indices = store.save_indices

    for axis_file_name in axes_file:
        axis_display = axis_file_to_display(axis_file_name)
        missing_tls = [tl for tl in target_layers
                       if overwrite or not (save_dir / "geometry" / geometry_csv_name(axis_display, tl)).exists()]
        if not missing_tls:
            print(f"Skipping ICL geometry for {axis_display} (all target CSVs exist)")
            continue

        hiddens_mm = store.hiddens(axis_file_name)
        scores = store.scores(axis_file_name)
        label_scores = scores['label_scores']  # (n_exp, 2, n_target, n_examples)

        for tl in missing_tls:
            tl_idx = store.layer_to_idx[tl]
            # Keep flip dimension un-flattened so LR accuracy can be computed per flip
            h = hiddens_mm[:, :, tl_idx].float().numpy()  # (n_exp, 2, n_saved, n_record_layers, hidden_size)
            gt_labels = label_scores[:, :, tl_idx]         # (n_exp, 2, n_examples)
            df_icl = analyze_geometry_per_icl_example(h, gt_labels, tl, record_layers, save_indices)
            df_icl.to_csv(save_dir / "geometry" / geometry_csv_name(axis_display, tl), index=False)
        del hiddens_mm


def analyze_glue_per_icl_example(all_hiddens, labels, target_layer, record_layers, save_indices,
                                 **glue_kw) -> pd.DataFrame:
    """GLUE metrics (analysis/glue_metrics.py) per ICL position and record layer.

    Same inputs, pooling (experiments x flips) and label split as analyze_geometry_per_icl_example, and the same
    (target_layer, record_layer, n_examples) keys, so the two CSVs can be merged. Works for any binary label rule."""
    n_exp, n_flip, n_saved = all_hiddens.shape[:3]
    labels = np.asarray(labels)[:, :, save_indices[:n_saved]].reshape(n_exp * n_flip, n_saved)
    records = []
    for rl_idx, record_layer in enumerate(record_layers):
        h = all_hiddens[:, :, :, rl_idx, :].reshape(n_exp * n_flip, n_saved, -1)
        for pos_idx in trange(1, n_saved, desc=f"GLUE tl={target_layer} rl={record_layer}", leave=False):
            mask = labels[:, pos_idx] == 0
            if min(mask.sum(), (~mask).sum()) < 2:   # one class (nearly) empty at this position
                row = {k: float("nan") for k in GLUE_KEYS}
            else:
                row = glue_analysis([h[mask, pos_idx], h[~mask, pos_idx]], seed=pos_idx, **glue_kw)
            records.append({'target_layer': target_layer, 'record_layer': int(record_layer),
                            'n_examples': int(save_indices[pos_idx]), **row})
    return pd.DataFrame.from_records(records)


def compute_icl_glue_csvs(save_dir: Path, axes_file: list[str], out_dir: Path | None = None,
                          overwrite: bool = False, target_layers: list[int] | None = None, **glue_kw):
    """Per-(axis x target_layer) GLUE CSVs. Reads experiment outputs from save_dir and writes to
    out_dir/geometry/ (default save_dir), so another run's results can be analysed without writing into it."""
    out_geom = (out_dir or save_dir) / "geometry"
    os.makedirs(out_geom, exist_ok=True)
    store = ExperimentStore(save_dir)
    for axis_file in axes_file:
        axis_display = axis_file_to_display(axis_file)
        todo = [tl for tl in (target_layers or store.target_layers.tolist())
                if overwrite or not (out_geom / glue_csv_name(axis_display, tl)).exists()]
        if not todo:
            print(f"Skipping GLUE for {axis_display} (all target CSVs exist)")
            continue
        hiddens_mm = store.hiddens(axis_file)
        label_scores = store.scores(axis_file)['label_scores']   # (n_exp, 2, n_target, n_examples)
        for tl in todo:
            tl_idx = store.layer_to_idx[tl]
            df = analyze_glue_per_icl_example(hiddens_mm[:, :, tl_idx].float().numpy(), label_scores[:, :, tl_idx],
                                              tl, store.record_layers, store.save_indices, **glue_kw)
            df.to_csv(out_geom / glue_csv_name(axis_display, tl), index=False)
        del hiddens_mm


def _axis_colors(axes_list):
    """LR=red, PCs=viridis_r (PC1=yellow → higher PCs=purple)."""
    cmap = plt.get_cmap('viridis_r')
    pc_axes = [a for a in axes_list if a != 'LR']
    colors = {}
    for i, ax_name in enumerate(pc_axes):
        colors[ax_name] = cmap(i / max(len(pc_axes) - 1, 1))
    if 'LR' in axes_list:
        colors['LR'] = 'red'
    return colors


def _plot_axis_metric(ax, df, x_col, metric, axes_list, smooth_window=1):
    """Plot metric lines colored by axis. LR=red, PCs=viridis_r."""
    colors = _axis_colors(axes_list)
    for axis in axes_list:
        axis_df = df[df['axis'] == axis].sort_values(x_col)
        plot_line_with_band(ax, axis_df[x_col].values, axis_df[metric].values,
                            color=colors[axis], smooth_window=smooth_window, lw=1.5, alpha=0.8)
    ax.set_xlabel(XLABEL_MAP.get(x_col, x_col))
    title = METRIC_TITLES.get(metric, metric)
    ax.set_ylabel(title)
    ax.set_title(title)
    if metric == 'capacity_combined':
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(-2, 2), useMathText=True)


def _plot_icl_metric(ax, df, x_col, metric, smooth_window=1) -> Normalize:
    """Plot metric lines colored by n_examples (coolwarm). Returns norm for colorbar."""
    n_examples_unique = sorted(df['n_examples'].unique())
    cmap = plt.get_cmap('coolwarm')
    norm = Normalize(vmin=min(n_examples_unique), vmax=max(n_examples_unique))

    for n_ex in n_examples_unique:
        n_ex_df = df[df['n_examples'] == n_ex].sort_values(x_col)
        plot_line_with_band(ax, n_ex_df[x_col].values, n_ex_df[metric].values,
                            color=cmap(norm(n_ex)), smooth_window=smooth_window, lw=1, alpha=0.7)

    ax.set_xlabel(XLABEL_MAP.get(x_col, x_col))
    title = METRIC_TITLES.get(metric, metric)
    ax.set_ylabel(title)
    ax.set_title(title)
    if metric == 'capacity_combined':
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(-2, 2), useMathText=True)
    return norm


def _add_axis_colorbar(cax, axes_list):
    """Add colorbar for PC axes (LR is separately red, not in colorbar)."""
    pc_axes = [a for a in axes_list if a != 'LR']
    cmap = plt.get_cmap('viridis_r')
    norm = Normalize(vmin=0, vmax=max(len(pc_axes) - 1, 1))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=cax)
    cbar.set_ticks(range(len(pc_axes)))
    cbar.set_ticklabels(pc_axes)
    cax.invert_yaxis()


def _add_icl_colorbar(cax, norm):
    """Add coolwarm colorbar for n_examples."""
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap('coolwarm'), norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=cax, label='# Examples')
    vmin, vmax = norm.vmin, norm.vmax
    vmid = (vmin + vmax) / 2
    cbar.set_ticks([vmin, vmid, vmax])


def _make_axis_figure(metrics, df, x_col, axes_list, save_path, smooth_window=1):
    """Create figure with N metric subplots + colorbar, colored by axis (viridis_r)."""
    n = len(metrics)
    fig = plt.figure(figsize=(2.2 * n + 0.3, 2), constrained_layout=True)
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1] * n + [0.05])
    axes = [fig.add_subplot(gs[0, i]) for i in range(n)]
    cax = fig.add_subplot(gs[0, n])

    for ax, metric in zip(axes, metrics):
        _plot_axis_metric(ax, df, x_col, metric, axes_list, smooth_window)
    _add_axis_colorbar(cax, axes_list)

    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def _make_axis_figure_single(metric, df, x_col, axes_list, save_path, smooth_window=1):
    """Create single-subplot figure with legend, colored by axis (viridis_r)."""
    fig, ax = plt.subplots(figsize=(3, 2), constrained_layout=True)
    _plot_axis_metric(ax, df, x_col, metric, axes_list, smooth_window)
    colors = _axis_colors(axes_list)
    handles = legend_handles([colors[a] for a in axes_list])
    ax.legend(handles, axes_list, fontsize=7, loc='best')

    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def _make_icl_figure(metrics, df, x_col, save_path, smooth_window=1):
    """Create figure with N metric subplots + colorbar, colored by n_examples (coolwarm)."""
    n = len(metrics)
    fig = plt.figure(figsize=(2.2 * n + 0.3, 2), constrained_layout=True)
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1] * n + [0.05])
    axes = [fig.add_subplot(gs[0, i]) for i in range(n)]
    cax = fig.add_subplot(gs[0, n])

    norm = None
    for ax, metric in zip(axes, metrics):
        norm = _plot_icl_metric(ax, df, x_col, metric, smooth_window)
    _add_icl_colorbar(cax, norm)

    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def _make_icl_figure_single(metric, df, x_col, save_path, smooth_window=1):
    """Create single-subplot figure with coolwarm colorbar, colored by n_examples."""
    fig = plt.figure(figsize=(3.3, 2), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.05])
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])

    norm = _plot_icl_metric(ax, df, x_col, metric, smooth_window)
    _add_icl_colorbar(cax, norm)

    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def plot_layer_geometry_axes_by_record_layers(df: pd.DataFrame, axes_list: list, save_dir: Path,
                                              n_icl_values=None):
    """Geometry vs record_layer for each (target_layer, n_icl), colored by axis.

    Produces geometry (4 subplots) + accuracy (1 subplot) for each combination.
    """
    geom_dir = save_dir / "geometry"
    if n_icl_values is None:
        n_icl_values = [10, int(df['n_examples'].max())]

    for tl in sorted(df['target_layer'].unique()):
        for n_icl in n_icl_values:
            sub = df[(df['target_layer'] == tl) & (df['n_examples'] == n_icl)]
            if sub.empty:
                continue
            suffix = f'target{tl}_nicl{n_icl}'
            _make_axis_figure(GEOMETRY_METRICS, sub, 'record_layer', axes_list,
                              geom_dir / f'axes_by_record_layers_geom_{suffix}.{PLOT_FORMAT}')
            _make_axis_figure_single('lr_accuracy', sub, 'record_layer', axes_list,
                                     geom_dir / f'axes_by_record_layers_acc_{suffix}.{PLOT_FORMAT}')


def plot_layer_geometry_axes_by_examples(df: pd.DataFrame, axes_list: list, save_dir: Path,
                                         smooth_window: int = 30):
    """Geometry vs n_examples, colored by axis. One figure per (target_layer, record_layer) pair."""
    geom_dir = save_dir / "geometry"
    for tl in sorted(df['target_layer'].unique()):
        for rl in sorted(df['record_layer'].unique()):
            sub = df[(df['target_layer'] == tl) & (df['record_layer'] == rl)]
            if sub.empty:
                continue
            suffix = f'target{tl}_record{rl}'
            _make_axis_figure(GEOMETRY_METRICS, sub, 'n_examples', axes_list,
                              geom_dir / f'axes_by_examples_geom_{suffix}.{PLOT_FORMAT}', smooth_window)
            _make_axis_figure_single('lr_accuracy', sub, 'n_examples', axes_list,
                                     geom_dir / f'axes_by_examples_acc_{suffix}.{PLOT_FORMAT}', smooth_window)


def plot_axis_geometry_examples_by_record_layers(df: pd.DataFrame, axes_list: list, save_dir: Path):
    """Geometry vs record_layer, colored by n_examples (coolwarm). One figure per (target_layer, axis) pair."""
    geom_dir = save_dir / "geometry"
    for tl in sorted(df['target_layer'].unique()):
        for axis in axes_list:
            sub = df[(df['target_layer'] == tl) & (df['axis'] == axis)]
            if sub.empty:
                continue
            suffix = f'target{tl}_{axis}'
            _make_icl_figure(GEOMETRY_METRICS, sub, 'record_layer',
                             geom_dir / f'examples_by_record_layers_geom_{suffix}.{PLOT_FORMAT}')
            _make_icl_figure_single('lr_accuracy', sub, 'record_layer',
                                    geom_dir / f'examples_by_record_layers_acc_{suffix}.{PLOT_FORMAT}')


SNR_NO_BIAS = 'snr_no_bias'


def add_snr_no_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Add distance-only SNR from saved geometry terms (no-op if terms absent)."""
    if {'dist_norm', 'noise'}.issubset(df.columns):
        df = df.copy()
        df[SNR_NO_BIAS] = np.divide(
            0.5 * (df['dist_norm'].to_numpy() ** 2),
            df['noise'].to_numpy(),
            out=np.full(len(df), np.nan, dtype=float),
            where=df['noise'].to_numpy() > 0,
        )
    return df


def load_geometry_csvs(save_dir: Path, axes_display: list, target_layers: list,
                       skip_missing: bool = False, snr_no_bias: bool = False) -> pd.DataFrame | None:
    """Load and combine per-(axis, target_layer) geometry CSVs into one long frame.

    skip_missing: tolerate absent CSVs (summary aggregation over partial runs);
                  the default raises so the prep/correlation flow surfaces gaps.
    snr_no_bias: attach the distance-only SNR column to each loaded frame.
    Returns None only when skip_missing is set and no CSVs were found.
    """
    dfs = []
    geom_dir = save_dir / "geometry"
    for axis_display in axes_display:
        for tl in target_layers:
            csv_path = geom_dir / geometry_csv_name(axis_display, tl)
            if skip_missing and not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            if snr_no_bias:
                df = add_snr_no_bias(df)
            df['axis'] = axis_display
            dfs.append(df)
    if skip_missing and not dfs:
        return None
    return pd.concat(dfs, ignore_index=True)


def correlate_geometry_accuracy(save_dir: Path, axes_list: list, target_layers: list, pcs: list, name: str,
                                record_layers: list | None = None, plot: bool = True):
    """Correlate geometry metrics with prediction accuracy across axes, layers, n_examples.

    record_layers: if given, filter to these record_layers before averaging; otherwise use all.
    plot: if False, compute stats only and skip the scatter PNG (for data-only baselines).
    """
    df_geom = load_geometry_csvs(save_dir, axes_list, target_layers)
    if record_layers is not None:
        df_geom = df_geom[df_geom['record_layer'].isin(record_layers)]
    # Average over record_layers for correlation
    metric_cols = [c for c in df_geom.columns if c not in ['axis', 'target_layer', 'record_layer', 'n_examples']]
    df_geom = df_geom.groupby(['axis', 'target_layer', 'n_examples'], as_index=False)[metric_cols].mean()

    metrics_data = load(save_dir / 'prediction_results.pkl')
    acc_mean = metrics_data['acc'].mean(axis=2)  # (n_pcs, n_target, n_samples)
    # acc_mean axis=1 is positional (matches target_layers order)
    target_layer_to_idx = {l: i for i, l in enumerate(target_layers)}

    # Build accuracy DataFrame: map pcs to axis labels (-1 -> 'LR', N -> 'PCN')
    axis_map = {pc: axis_display_name(pc) for pc in pcs}
    n_samples = acc_mean.shape[2]
    records = [
        {'axis': axis_map[pc], 'target_layer': layer, 'n_examples': n_ex,
         'accuracy': acc_mean[i_pc, target_layer_to_idx[layer], n_ex]}
        for i_pc, pc in enumerate(pcs) if axis_map[pc] in axes_list
        for layer in target_layers
        for n_ex in range(1, n_samples)
    ]
    df_acc = pd.DataFrame(records)
    df_merged = df_geom.merge(df_acc, on=['axis', 'target_layer', 'n_examples'])
    stats = _compute_geometry_accuracy_stats(df_merged, name)
    if plot:
        _plot_geometry_accuracy_scatter(df_merged, save_dir, name, stats)
    return stats


def _compute_geometry_accuracy_stats(df: pd.DataFrame, name: str) -> list[dict]:
    """Pearson r/p of each geometry metric vs accuracy."""
    stats = []
    for metric in GEOMETRY_METRICS:
        x, y = df[metric].values, df['accuracy'].values
        r, p = pearsonr(x, y)
        stats.append({'subset': name, 'metric': metric, 'r': r, 'p': p, 'n': len(x)})
    return stats


def _plot_geometry_accuracy_scatter(df: pd.DataFrame, save_dir: Path, name: str, stats: list[dict]):
    """Scatter plots of geometry metrics vs accuracy with regression lines."""
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.8), constrained_layout=True, sharey=True)
    stats_by_metric = {s['metric']: s for s in stats}

    for ax, metric in zip(axes, GEOMETRY_METRICS):
        title = METRIC_TITLES[metric]
        x, y = df[metric].values, df['accuracy'].values
        r, p = stats_by_metric[metric]['r'], stats_by_metric[metric]['p']

        ax.scatter(x, y, alpha=0.2, s=8, c='steelblue')
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.array([x.min(), x.max()])
        ax.plot(x_line, slope * x_line + intercept, 'r-', lw=1.5)
        ax.set_ylim(0.4, 1)
        ax.set_xlabel(title)
        if ax == axes[0]:
            ax.set_ylabel('Accuracy')
        ax.text(0.95, 0.95, f'r = {r:.2f}\n{format_pvalue(p)}', transform=ax.transAxes, fontsize=8,
                ha='right', va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7, edgecolor='none'))

    plt.savefig(save_dir / 'geometry' / f'geometry_vs_accuracy_{name}.png', **PLOT_PARAMS)
    plt.close()


def main(model: str, dataset: str):
    set_mpl()
    cfg = load_exp_cfg(model)
    pc_numbers = cfg.all_pc_exp

    axes_file = get_axis_file_names(pc_numbers)       # ['lr', 'pcascore_pc1', ...]
    axes_display = get_axis_display_names(pc_numbers)  # ['LR', 'PC1', ...]

    # Static hidden states
    prep_dir = get_prep_dir(cfg.model_name, dataset)
    os.makedirs(prep_dir / "geometry", exist_ok=True)

    initial_csv = prep_dir / "geometry" / "geometry_analysis.csv"
    if OVERWRITE or not initial_csv.exists():
        X, y = load_hidden_data(prep_dir, cfg.process_hidden_method)
        pca_classifiers = load_clf_dispatch(prep_dir / f"hidden_{cfg.process_hidden_method}_classifiers_pcascore_pc1.pkl")
        df = analyze_initial_geometry(X, y, pca_classifiers, pc_numbers)
        df.to_csv(initial_csv, index=False)
        geom_dir = prep_dir / "geometry"
        _make_axis_figure(GEOMETRY_METRICS, df, 'layer', axes_display,
                          geom_dir / f'initial_geometry.{PLOT_FORMAT}')
        _make_axis_figure_single('lr_accuracy', df, 'layer', axes_display,
                                 geom_dir / f'initial_accuracy.{PLOT_FORMAT}')
    else:
        print(f"Skipping initial geometry (exists: {initial_csv})")

    # ICL example-by-example
    save_dir = get_experiment_dir(cfg.model_name, cfg.model_name, dataset)
    compute_icl_geometry_csvs(save_dir, axes_file, overwrite=OVERWRITE)

    store = ExperimentStore(save_dir)
    target_layers = store.target_layers.tolist()
    record_layers = store.record_layers

    combined_df = load_geometry_csvs(save_dir, axes_display, target_layers)
    plot_layer_geometry_axes_by_record_layers(combined_df, axes_display, save_dir)
    plot_layer_geometry_axes_by_examples(combined_df, axes_display, save_dir)
    plot_axis_geometry_examples_by_record_layers(combined_df, axes_display, save_dir)

    # Geometry vs Accuracy Correlation
    pcs = [-1] + pc_numbers
    pred_results_path = save_dir / 'prediction_results.pkl'
    if pred_results_path.exists():
        rl = record_layers.tolist()
        mid_rl = rl[len(rl) // 2]
        final_rl = rl[-1]
        all_stats = []
        all_stats += correlate_geometry_accuracy(save_dir, axes_display, target_layers, pcs, 'all')
        all_stats += correlate_geometry_accuracy(save_dir, axes_display, target_layers, pcs, 'mid_layer', record_layers=[mid_rl])
        all_stats += correlate_geometry_accuracy(save_dir, axes_display, target_layers, pcs, 'final_layer', record_layers=[final_rl])
        pd.DataFrame(all_stats).to_csv(save_dir / 'geometry' / 'geometry_accuracy_correlations.csv', index=False)
    else:
        print(f"Skipping geometry-accuracy correlation (missing: {pred_results_path})")


def main_icl_only(model: str, dataset: str, axes_file: list[str]):
    """ICL-dynamics geometry for an explicit list of axis file names (e.g. ['xor_pc1_pc2']).

    Writes the per-(axis, layer) CSVs and the ICL geometry plots only. It skips the static (no-ICL) geometry and the
    geometry-vs-accuracy correlation, which are built around the integer LR/PC axes and the cached prediction results.
    """
    set_mpl()
    cfg = load_exp_cfg(model)
    save_dir = get_experiment_dir(cfg.model_name, cfg.model_name, dataset)
    compute_icl_geometry_csvs(save_dir, axes_file, overwrite=OVERWRITE)

    store = ExperimentStore(save_dir)
    target_layers = store.target_layers.tolist()
    axes_display = [axis_file_to_display(a) for a in axes_file]
    combined_df = load_geometry_csvs(save_dir, axes_display, target_layers)
    plot_layer_geometry_axes_by_record_layers(combined_df, axes_display, save_dir)
    plot_layer_geometry_axes_by_examples(combined_df, axes_display, save_dir)
    plot_axis_geometry_examples_by_record_layers(combined_df, axes_display, save_dir)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3_4b")
    parser.add_argument("--dataset", default="commonsense")
    parser.add_argument("--axes", nargs="+", default=None,
                        help="Axis file names (e.g. xor_pc1_pc2). If given, run ICL-dynamics geometry for just these "
                             "axes (no static geometry / accuracy correlation); default runs the full LR+PC analysis.")
    parser.add_argument("--glue", action="store_true",
                        help="Only compute GLUE CSVs (glue_per_icl_example_*) for --axes (default: LR + PC axes)")
    parser.add_argument("--exp_dir", type=Path, default=None, help="GLUE: experiment dir to read (default: this repo's)")
    parser.add_argument("--out_dir", type=Path, default=None, help="GLUE: write CSVs to OUT_DIR/geometry (default: --exp_dir)")
    parser.add_argument("--glue_n_t", type=int, default=200)
    parser.add_argument("--targets", type=int, nargs="+", default=None, help="GLUE: only these labeling layers")
    parser.add_argument("--glue_solver", choices=["nnls", "pgd"], default="nnls")
    args = parser.parse_args()
    if args.glue:
        cfg = load_exp_cfg(args.model)
        exp_dir = args.exp_dir or get_experiment_dir(cfg.model_name, cfg.model_name, args.dataset)
        compute_icl_glue_csvs(exp_dir, args.axes or get_axis_file_names(cfg.all_pc_exp), out_dir=args.out_dir,
                              overwrite=OVERWRITE, target_layers=args.targets, n_t=args.glue_n_t,
                              solver=args.glue_solver)
    elif args.axes:
        main_icl_only(args.model, args.dataset, args.axes)
    else:
        main(args.model, args.dataset)
