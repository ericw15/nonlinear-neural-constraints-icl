"""Cognitive models for ICL behavior analysis.

Implements prototype, exemplar (fixed/adaptive bandwidth), nearest-neighbor,
online gradient descent (SGD/AdaGrad), Bayesian, and linear Kalman models.

All models take batched inputs and produce batched outputs:
  Input:  hiddens [batch, seq, hidden_size], labels [batch, seq] (0-indexed), n_classes
  Output: logits [batch, seq, n_classes] - raw logits per class

Reference: Sorscher, et al. (2022). Neural representational geometry underlies few-shot concept learning.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from typing import Dict, List, Union
from tqdm import tqdm
from datasets import load_from_disk, Dataset
from scipy.special import log_softmax
from analysis.plotter import set_mpl, PLOT_PARAMS
from analysis.plot_pred import get_metrics
from configs.settings import get_axis_file_names, get_experiment_dir, normalize_labels, axis_display_name, axis_file_to_display, OVERWRITE
from utils import load_exp_cfg, ExperimentStore
from analysis.online_models import EPS, LARGE_BF_NEG, Prototype, Exemplar, NearestNeighbor, OnlineGD, OptimalBayesian, OptimalLinear

BATCH_SIZE = 16  # batch size for memory-intensive pairwise computations
DTYPE = torch.bfloat16
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
PLOT_FORMAT = 'pdf'
COG_MODELS = {
    'prototype': (Prototype, {}),
    'exemplar': (Exemplar, {'batch_size': BATCH_SIZE}),
    '1nn': (NearestNeighbor, {'batch_size': BATCH_SIZE}),
    'ogd': (OnlineGD, {}),
    'ogd_lr0.1_wd0.01': (OnlineGD, {'learning_rate': 0.1, 'weight_decay': 0.01}),
    'ogd_lr0.02_wd0': (OnlineGD, {'learning_rate': 0.02, 'weight_decay': 0.0}),
    'bayesian': (OptimalBayesian, {}),
    'kalman': (OptimalLinear, {}),
}
MODEL_DISPLAY = {
    'prototype': 'Prototype', 'exemplar': 'Exemplar', '1nn': '1-NN',
    'ogd_best': 'OGD', 'bayesian': 'Bayesian', 'kalman': 'Kalman',
}
COG_MODEL_ORDER = list(MODEL_DISPLAY.keys())


def to_tensor(x: Union[np.ndarray, torch.Tensor], dtype=DTYPE) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype, device=DEVICE)
    return torch.from_numpy(x).to(dtype=dtype, device=DEVICE)


def normalize_hiddens(hiddens: torch.Tensor) -> torch.Tensor:
    """Center and L2-normalize hidden states to unit variance.

    Normalization is computed jointly over batch and sequence dims (0, 1),
    making representations comparable within a given batch.
    """
    centered = hiddens - hiddens.mean(dim=(0, 1), keepdim=True)
    return F.normalize(centered, p=2, dim=-1) * (centered.shape[-1] ** 0.5)


def create_model(name: str, dtype: torch.dtype = DTYPE, device: str = DEVICE, **kwargs):
    cls, defaults = COG_MODELS[name]
    return cls(dtype=dtype, device=device, **{**defaults, **kwargs})


def eval_cog_models(hiddens_np, gt_labels, record_layer_idx=None, model_names=None) -> Dict[str, np.ndarray]:
    """Run cognitive models on ICL hidden states and return predicted logits.

    hiddens_np: (batch, n_saved, n_record_layers, hidden_size) or (batch, n_saved, hidden_size).
    gt_labels: (batch, n_examples) — shown labels (what model saw in the prompt).
    record_layer_idx: if hiddens are 4D, selects which record layer to use.
    """
    if model_names is None:
        model_names = list(COG_MODELS.keys())

    if record_layer_idx is not None and hiddens_np.ndim == 4:
        hiddens_np = hiddens_np[:, :, record_layer_idx, :]  # (batch, n_saved, hidden_size)

    hiddens = to_tensor(hiddens_np)
    hiddens = normalize_hiddens(hiddens)
    labels = gt_labels.astype(np.int64)
    labels, n_classes = normalize_labels(labels)
    labels = torch.from_numpy(labels).long().to(DEVICE)

    logits_dict = {}
    for name in model_names:
        model = create_model(name)
        logits = model.forward(hiddens, labels, n_classes)
        logits_dict[name] = logits.cpu().to(torch.float32).numpy()

    return logits_dict


def fit_binary_temperature(cog_logits: np.ndarray, llm_probs: np.ndarray) -> float:
    """Fit temperature beta via linear regression in log-odds space (binary only)."""
    if cog_logits.shape[-1] != 2 or llm_probs.shape[-1] != 2:
        raise ValueError(f"fit_binary_temperature requires n_classes=2, got shapes {cog_logits.shape}, {llm_probs.shape}")

    cog_diff = (cog_logits[:, :, 1] - cog_logits[:, :, 0]).flatten()
    p = np.clip(llm_probs, EPS, 1 - EPS)
    llm_diff = (np.log(p[:, :, 1]) - np.log(p[:, :, 0])).flatten()

    valid = cog_logits.min(axis=-1).flatten() >= (LARGE_BF_NEG * 0.9)
    cog_diff, llm_diff = cog_diff[valid], llm_diff[valid]
    cog_std = np.std(cog_diff)
    cog_diff_scaled = cog_diff / cog_std
    beta_scaled = (cog_diff_scaled @ llm_diff) / (cog_diff_scaled @ cog_diff_scaled + EPS)
    return beta_scaled / cog_std


def soft_cross_entropy(cog_logits: np.ndarray, llm_probs: np.ndarray, beta: float) -> float:
    """Compute soft cross-entropy between temperature-scaled cognitive logits and LLM probs."""
    valid = cog_logits.min(axis=-1) >= (LARGE_BF_NEG * 0.9)
    cog_logits, llm_probs = cog_logits[valid], llm_probs[valid]
    scaled_logits = beta * cog_logits
    cog_log_probs = log_softmax(scaled_logits, axis=-1)
    llm_probs = np.clip(llm_probs, EPS, 1 - EPS)
    ce_per_sample = -np.sum(llm_probs * cog_log_probs, axis=-1)
    return np.mean(ce_per_sample)


def compute_accuracy(cog_logits: np.ndarray, llm_probs: np.ndarray, beta: float) -> float:
    """Compute accuracy: fraction where cog model and LLM agree on argmax class."""
    scaled_logits = beta * cog_logits
    cog_pred = np.argmax(scaled_logits, axis=-1)
    llm_pred = np.argmax(llm_probs, axis=-1)
    return np.mean(cog_pred == llm_pred)


def _fit_all_metrics_gpu(all_cog_logits, llm_probs, true_probs):
    """Batched temperature fitting + metrics on GPU via einsum.

    all_cog_logits: (M, R, S, 2) — M models, R rows, S saved examples, 2 classes
    llm_probs:      (R, S, 2)    — LLM probability predictions
    true_probs:     (R, S, 2)    — ground-truth one-hot labels
    Returns: betas (M, 2), losses (M, 2), accs (M, 2) — dim 1 = [llm, true]
    """
    M = all_cog_logits.shape[0]

    # Stack targets: (T=2, R, S, 2)
    targets = torch.stack([llm_probs, true_probs])

    # --- fit_binary_temperature batched ---
    cog_diff = all_cog_logits[..., 1] - all_cog_logits[..., 0]  # (M, R, S)
    cog_flat = cog_diff.reshape(M, -1)                            # (M, N)

    p = targets.clamp(EPS, 1 - EPS)
    tgt_diff = p[..., 1].log() - p[..., 0].log()                 # (T, R, S)
    tgt_flat = tgt_diff.reshape(targets.shape[0], -1)             # (T, N)

    # Per-model validity mask (sentinel filtering)
    valid = all_cog_logits.min(dim=-1).values >= (LARGE_BF_NEG * 0.9)  # (M, R, S)
    valid_flat = valid.reshape(M, -1).float()                           # (M, N)
    n_valid = valid_flat.sum(-1)                                        # (M,)

    # Per-model std on valid entries only
    cog_masked = cog_flat * valid_flat
    cog_mean = cog_masked.sum(-1) / n_valid                             # (M,)
    cog_var = ((cog_flat - cog_mean[:, None]).pow(2) * valid_flat).sum(-1) / n_valid
    cog_std = cog_var.sqrt()                                            # (M,)

    cog_scaled = cog_flat / cog_std[:, None] * valid_flat               # (M, N)

    # Target masked by per-model validity: (M, T, N)
    tgt_masked = tgt_flat[None, :, :] * valid_flat[:, None, :]

    numer = torch.einsum('mn,mtn->mt', cog_scaled, tgt_masked)         # (M, T)
    denom = torch.einsum('mn,mn->m', cog_scaled, cog_scaled) + EPS     # (M,)
    betas = numer / denom[:, None] / cog_std[:, None]                   # (M, T)

    # --- soft_cross_entropy batched ---
    scaled = torch.einsum('mt,mrsc->mtrsc', betas, all_cog_logits)     # (M, T, R, S, 2)
    log_probs = scaled - scaled.logsumexp(dim=-1, keepdim=True)

    p_tgt = targets[None].clamp(EPS, 1 - EPS)                          # (1, T, R, S, 2)
    ce = -(p_tgt * log_probs).sum(dim=-1)                               # (M, T, R, S)

    valid_4d = valid[:, None, :, :].float()                             # (M, 1, R, S)
    losses = (ce * valid_4d).sum(dim=(-1, -2)) / valid_4d.sum(dim=(-1, -2))  # (M, T)

    # --- Batched accuracy over all positions (no validity filtering) ---
    cog_pred = scaled.argmax(dim=-1)                                    # (M, T, R, S)
    tgt_pred = targets.argmax(dim=-1)[None]                             # (1, T, R, S)
    accs = (cog_pred == tgt_pred).float().mean(dim=(-1, -2))            # (M, T)

    return betas, losses, accs


def run_cog_models_for_axes(axes_names, save_dir, record_layers, output_dir, repr_mode='target'):
    """Run cognitive models on all axes, saving one consolidated dataset per repr_mode.

    Iterates record_layers (5 layers where hiddens were saved). For each target_layer
    that matches a record layer, loads the slice and runs cognitive models.
    Hiddens memmap shape: (n_exp, 2, n_layers, n_saved, n_record_layers, hidden_size).

    repr_mode: 'target' uses same-layer representation (record_layer_idx=i_rl),
               'final' always uses the deepest record layer.
    """
    store = ExperimentStore(save_dir)
    all_data = {name: [] for name in COG_MODELS}
    all_probs, all_layers, all_axes = [], [], []

    for axis_name in axes_names:
        hiddens_mm = store.hiddens(axis_name)
        scores = store.scores(axis_name)
        label_scores = scores['label_scores']       # (n_exp, 2, n_target, n_examples)
        llm_probs_all = scores['all_example_est_probs']  # (n_exp, 2, n_target, n_examples, 2)

        for i_rl, layer in enumerate(tqdm(record_layers, desc=f"Layers ({axis_name})", leave=False)):
            layer_idx = store.layer_to_idx[layer]
            # Slice hiddens for this target_layer, convert bf16→float32 numpy
            # hiddens_mm[:, :, layer_idx]: (n_exp, 2, n_saved, n_record_layers, hidden_size)
            h = hiddens_mm[:, :, layer_idx].float().numpy()
            n_exp, n_flip = h.shape[:2]
            h_flat = h.reshape(n_exp * n_flip, *h.shape[2:])  # (n_exp*2, n_saved, n_record_layers, hidden_size)

            # Shown labels: both flip conditions, sliced to save_indices
            gt_flat = label_scores[:, :, layer_idx][:, :, store.save_indices].reshape(n_exp * n_flip, -1)

            rl_idx = i_rl if repr_mode == 'target' else len(record_layers) - 1
            logits_dict = eval_cog_models(h_flat, gt_flat, record_layer_idx=rl_idx)

            for name, logits in logits_dict.items():
                all_data[name].append(logits)

            # LLM probs for this layer — slice to save_indices to match hiddens
            layer_probs = llm_probs_all[:, :, layer_idx][:, :, store.save_indices].reshape(n_exp * n_flip, -1, 2)
            all_probs.append(layer_probs)
            all_layers.extend([layer] * (n_exp * n_flip))
            all_axes.extend([axis_name] * (n_exp * n_flip))

        del hiddens_mm

    data = {'axis': all_axes, 'layer': all_layers}
    data['probs'] = list(np.concatenate(all_probs, axis=0))
    for name in COG_MODELS:
        data[f'{name}_logits'] = list(np.concatenate(all_data[name], axis=0))

    Dataset.from_dict(data).save_to_disk(output_dir / f"cog_logits_{repr_mode}")
    print(f"Saved to {output_dir / f'cog_logits_{repr_mode}'}")


def fit_temperatures_for_axes(axes_names, save_dir, output_dir, repr_mode='target', save_name=None):
    """Fit temperatures and compute metrics for all axes using GPU-batched computation."""
    if save_name is None:
        save_name = f"temperature_fits_{repr_mode}"
    store = ExperimentStore(save_dir)
    model_names = list(COG_MODELS.keys())
    results = []

    # Single bulk load of consolidated dataset
    cog_ds = load_from_disk(output_dir / f"cog_logits_{repr_mode}")
    axes_arr = np.array(cog_ds['axis'])
    layers_arr = np.array(cog_ds['layer'])
    probs_all = to_tensor(np.array(cog_ds['probs']), dtype=torch.float32)
    logits_all = {
        name: to_tensor(np.array(cog_ds[f'{name}_logits']), dtype=torch.float32)
        for name in model_names
    }
    del cog_ds

    for axis_name in axes_names:
        scores = store.scores(axis_name)
        label_scores = scores['label_scores']
        axis_mask = axes_arr == axis_name

        for layer in np.unique(layers_arr[axis_mask]):
            mask = torch.from_numpy(axis_mask & (layers_arr == layer)).to(DEVICE)
            llm_probs = probs_all[mask]                              # (R, S, 2)
            n_classes = llm_probs.shape[-1]

            # Shown labels → one-hot: both flip conditions, sliced to save_indices
            gt_labels = label_scores[:, :, store.layer_to_idx[layer]][:, :, store.save_indices].reshape(-1, len(store.save_indices))
            true_labels, _ = normalize_labels(gt_labels.astype(np.int64))
            true_probs = to_tensor(np.eye(n_classes)[true_labels], dtype=torch.float32)

            # Stack all model logits: (M, R, S, 2)
            all_cog = torch.stack([logits_all[name][mask] for name in model_names])

            betas, losses, accs = _fit_all_metrics_gpu(all_cog, llm_probs, true_probs)
            betas, losses, accs = betas.cpu().numpy(), losses.cpu().numpy(), accs.cpu().numpy()

            for i, name in enumerate(model_names):
                results.append({
                    'axis': axis_name, 'layer': layer, 'model': name,
                    'beta': betas[i, 0], 'loss': losses[i, 0], 'acc': accs[i, 0],
                    'beta_true': betas[i, 1], 'loss_true': losses[i, 1], 'acc_true': accs[i, 1],
                })

    results = pd.DataFrame(results)
    results.to_csv(output_dir / f"{save_name}.csv", index=False)
    print(f"\nSaved to {output_dir / f'{save_name}.csv'}")


def get_model_colors(models: List[str], cmap_name: str = 'tab10') -> Dict[str, str]:
    cmap = plt.get_cmap(cmap_name)
    return {m: cmap(i) for i, m in enumerate(models)}


def select_best_ogd(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only best OGD variant per (axis, layer) based on acc."""
    ogd_models = [m for m in df['model'].unique() if m.startswith('ogd')]
    non_ogd = df[~df['model'].isin(ogd_models)].copy()
    ogd_df = df[df['model'].isin(ogd_models)].copy()
    idx = ogd_df.groupby(['axis', 'layer'])['acc'].idxmax()
    best_ogd = ogd_df.loc[idx].copy()
    best_ogd['model'] = 'ogd_best'
    return pd.concat([non_ogd, best_ogd], ignore_index=True)


def load_llm_icl_metrics(model_alias: str, dataset: str) -> pd.DataFrame | None:
    """Canonical LLM-ICL accuracy per (axis, layer), averaged over experiments and samples.

    Reads the authoritative prediction_results.pkl (same source as
    plot_pred.get_metrics); returns None if that cache is missing. The accuracy
    array has shape (n_axes, n_layers, n_exp, n_samples); get_metrics already
    averages over experiments, leaving (n_axes, n_layers, n_samples), and we
    take the per-(axis, layer) mean over samples here.
    """
    cfg = load_exp_cfg(model_alias)
    save_dir = get_experiment_dir(cfg.model_name, cfg.model_name, dataset)
    if not (save_dir / 'prediction_results.pkl').exists():
        return None
    pcs = [-1] + cfg.all_pc_exp
    acc = get_metrics(pcs, save_dir, n_exp=100, n_sample=cfg.n_icl_examples_report)['acc']  # (n_axes, n_layers, n_exp, n_samples)
    acc = acc.mean(axis=(2, 3))  # (n_axes, n_layers)
    layers = ExperimentStore(save_dir).record_layers.tolist()
    axis_names = [axis_display_name(pc) for pc in pcs]
    rows = [{'axis': ax, 'layer': layer, 'acc': acc[i_ax, i_layer]}
            for i_ax, ax in enumerate(axis_names)
            for i_layer, layer in enumerate(layers) if i_layer < acc.shape[1]]
    return pd.DataFrame(rows)


def _plot_cog_model_fit(model_order, df, layer, metric, title, output_path, cmap_name: str = 'tab10', optimal_df: pd.DataFrame = None, llm_icl_df: pd.DataFrame = None):
    layer_df = df[(df['layer'] == layer) & df['model'].isin(model_order)].copy()
    layer_df['model_display'] = layer_df['model'].map(MODEL_DISPLAY)
    layer_df['axis_display'] = layer_df['axis'].apply(axis_file_to_display)

    axes = layer_df['axis'].unique()
    axis_order = sorted([axis_file_to_display(a) for a in axes], key=lambda x: (x != 'LR', int(x[2:]) if x.startswith('PC') else 0))
    layer_df['axis_display'] = pd.Categorical(layer_df['axis_display'], categories=axis_order, ordered=True)
    layer_df = layer_df.sort_values('axis_display')

    present_models = [m for m in model_order if m in layer_df['model'].values]
    colors = get_model_colors(present_models, cmap_name)

    fig, ax = plt.subplots(figsize=(4, 3))
    line_kwargs = {'linewidth': 1.5, 'alpha': 0.75, 'marker': 'o', 'markersize': 6, 'markeredgewidth': 0}

    if llm_icl_df is not None:
        llm_layer = llm_icl_df[llm_icl_df['layer'] == layer].copy()
        llm_layer['axis_display'] = llm_layer['axis']  # load_llm_icl_metrics already returns display names
        llm_layer['axis_display'] = pd.Categorical(llm_layer['axis_display'], categories=axis_order, ordered=True)
        llm_layer = llm_layer.sort_values('axis_display')
        ax.plot(llm_layer['axis_display'], llm_layer['acc'], label='LLM-ICL', color='black', **line_kwargs)

    for model in present_models:
        model_data = layer_df[layer_df['model'] == model]
        display_name = MODEL_DISPLAY[model]
        ax.plot(model_data['axis_display'], model_data[metric], label=display_name, color=colors[model], **line_kwargs)

    if optimal_df is not None:
        opt_layer = optimal_df[optimal_df['layer'] == layer].copy()
        opt_layer['axis_display'] = opt_layer['axis'].apply(axis_file_to_display)
        opt_layer['axis_display'] = pd.Categorical(opt_layer['axis_display'], categories=axis_order, ordered=True)
        opt_layer = opt_layer.sort_values('axis_display')
        ax.plot(opt_layer['axis_display'], opt_layer['acc'], label='Optimal', color='grey', linestyle='--',
                linewidth=1.25, alpha=0.8)

    ax.set_xlabel('Classifier Axis')
    ax.set_ylabel('ICL Accuracy' if title == 'Solving ICL Task' else 'Predictive Accuracy')
    ax.set_title(f'{title} (Layer {layer})')
    ax.set_ylim(0.48, 1)
    ax.axhline(0.5, color='black', linestyle='dotted', alpha=0.5)
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, **PLOT_PARAMS)
    plt.close()


def plot_cog_model_fit(model_order, file_path, model_alias, dataset, layers=None, cmap_name='tab10', repr_mode='target'):
    """Generate line plots comparing cognitive models on predicting LLM behavior vs ground truth."""
    df = pd.read_csv(file_path / f"temperature_fits_{repr_mode}.csv")
    df = select_best_ogd(df)
    df = df[df['layer'].isin(layers)]
    optimal_path = file_path / "optimal_perf_mean.csv"
    optimal_df = pd.read_csv(optimal_path) if optimal_path.exists() else None
    llm_icl_df = load_llm_icl_metrics(model_alias, dataset)
    plot_configs = [('acc', 'Predicting LLM', 'acc_llm'),
                    ('acc_true', 'Solving ICL Task', 'acc_true')]
    for layer in layers:
        for metric, title, suffix in plot_configs:
            opt = optimal_df if title == 'Solving ICL Task' else None
            llm_icl = llm_icl_df if title == 'Solving ICL Task' else None
            _plot_cog_model_fit(model_order, df, layer=layer, metric=metric, title=title,
                                output_path=os.path.join(file_path, f'layer{layer}_{suffix}_{repr_mode}.{PLOT_FORMAT}'),
                                cmap_name=cmap_name, optimal_df=opt, llm_icl_df=llm_icl)


def _cog_legend_setup(cog_df: pd.DataFrame, model_order, cmap_name: str, append_llm: bool):
    """Resolve present models and the legend label/color lists shared by both bar plotters.

    When append_llm, an extra ('LLM-ICL', grey) entry is appended; callers slice
    off this trailing entry for panels that show only cognitive-model bars.
    """
    present_models = [m for m in model_order if m in cog_df['model'].unique()]
    palette = get_model_colors(present_models, cmap_name)
    legend_labels = [MODEL_DISPLAY[m] for m in present_models]
    legend_colors = [palette[m] for m in present_models]
    if append_llm:
        legend_labels.append('LLM-ICL')
        legend_colors.append('grey')
    return present_models, legend_labels, legend_colors


def _draw_cog_panel(ax, cog_df, llm_icl_df, metric, present_models,
                    legend_labels, legend_colors, errorbar):
    """Draw one cognitive-model bar panel, appending an LLM-ICL bar when given.

    cog_df is the (already model-filtered) frame; llm_icl_df adds a 'LLM-ICL' bar
    (dotted black edge) on its 'acc' column when not None. Returns nothing.
    """
    cog_df = cog_df[cog_df['model'].isin(present_models)].copy()
    cog_df['model_display'] = cog_df['model'].map(MODEL_DISPLAY)
    has_llm = llm_icl_df is not None
    if has_llm:
        llm_rows = pd.DataFrame({
            'model': 'llm_icl', 'model_display': 'LLM-ICL',
            'acc': np.nan, 'acc_true': llm_icl_df['acc'],
        })
        plot_df = pd.concat([cog_df, llm_rows], ignore_index=True)
        order, colors = legend_labels, legend_colors
    else:
        plot_df = cog_df
        order = legend_labels[:len(present_models)]
        colors = legend_colors[:len(present_models)]

    sns.barplot(data=plot_df, x='model_display', y=metric, hue='model_display',
                order=order, hue_order=order, palette=colors,
                errorbar=errorbar, ax=ax, legend=False, width=1.0)
    if has_llm:  # dotted edge marks the LLM-ICL bar (always drawn last)
        ax.patches[-1].set_linestyle('dotted')
        ax.patches[-1].set_edgecolor('black')
        ax.patches[-1].set_linewidth(0.8)


def _cog_legend(legend_ax, legend_labels, legend_colors, llm_linewidth, frameon):
    """Render the shared color-patch legend; the LLM-ICL patch gets a dotted edge."""
    handles = [Patch(facecolor=c, edgecolor='black', linestyle='dotted', linewidth=llm_linewidth, label=l)
               if l == 'LLM-ICL' else Patch(facecolor=c, label=l)
               for c, l in zip(legend_colors, legend_labels)]
    legend_ax.legend(handles=handles, loc='center left', frameon=frameon, fontsize=7)
    legend_ax.axis('off')


def plot_cog_mean_perf_bars(cog_df: pd.DataFrame, llm_icl_df, model_order, save_path,
                            errorbar='se', cmap_name='tab10', y_upper_lim=None):
    """Two-panel bar chart (Predicting LLM | Solving ICL Task) for one group, shared legend.

    cog_df: rows with columns [model, acc, acc_true, ...].
    llm_icl_df: DataFrame with 'acc' column for LLM-ICL (added to the ICL panel), or None.
    y_upper_lim: upper y-axis limit (lower fixed at 0.5). None = auto.
    """
    has_llm = llm_icl_df is not None
    present_models, legend_labels, legend_colors = _cog_legend_setup(cog_df, model_order, cmap_name, has_llm)

    fig = plt.figure(figsize=(4.5, 1.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[6, 6.5, 1.5], wspace=0.1)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    legend_ax = fig.add_subplot(gs[0, 2])

    # LLM-ICL bar belongs only to the 'acc_true' (Solving ICL Task) panel.
    plot_configs = [('acc', 'Predicting LLM', 'Predictive Accuracy', None),
                    ('acc_true', 'Solving ICL Task', 'ICL Accuracy', llm_icl_df)]

    for ax, (metric, title, ylabel, panel_llm) in zip(axes, plot_configs):
        _draw_cog_panel(ax, cog_df, panel_llm, metric, present_models,
                        legend_labels, legend_colors, errorbar)
        ax.set_xlabel('')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticklabels([])
        ax.tick_params(axis='x', length=0)
        ax.set_ylim(0.5, y_upper_lim)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))

    _cog_legend(legend_ax, legend_labels, legend_colors, llm_linewidth=0.5, frameon=False)
    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def plot_cog_paired_metric(cog_dfs: list[pd.DataFrame], llm_icl_dfs: list,
                           panel_labels: list[str], metric: str, ylabel: str,
                           model_order, save_path, errorbar='se', cmap_name='tab10',
                           y_upper_lim=None):
    """Two-panel bar chart showing one metric from two aggregation groups.

    cog_dfs[i], llm_icl_dfs[i]: cognitive-model df and LLM-ICL df for panel i.
    LLM-ICL bars are only added when metric == 'acc_true'.
    No subplot titles; panel_labels appear as x-axis labels.
    """
    include_llm = metric == 'acc_true' and any(df is not None for df in llm_icl_dfs)
    present_models, legend_labels, legend_colors = _cog_legend_setup(cog_dfs[0], model_order, cmap_name, include_llm)

    fig = plt.figure(figsize=(4.2, 1.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[6, 6, 1.2], wspace=0.05)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
    legend_ax = fig.add_subplot(gs[0, 2])
    axes = [ax0, ax1]

    for i, ax in enumerate(axes):
        panel_llm = llm_icl_dfs[i] if metric == 'acc_true' else None
        _draw_cog_panel(ax, cog_dfs[i], panel_llm, metric, present_models,
                        legend_labels, legend_colors, errorbar)
        ax.set_xlabel(panel_labels[i])
        ax.set_xticklabels([])
        ax.tick_params(axis='x', length=0)
        if i == 0:
            ax.set_ylim(0.5, y_upper_lim)
            ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
            ax.set_ylabel(ylabel)
        else:
            ax.set_ylabel('')
            ax.tick_params(labelleft=False)

    _cog_legend(legend_ax, legend_labels, legend_colors, llm_linewidth=0.6, frameon=True)
    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def plot_cog_model_mean_perf(model_order, file_path, model_alias, dataset, layers=None, cmap_name='tab10', repr_mode='target'):
    """Generate bar plots of mean model performance with std error bars."""
    df = pd.read_csv(file_path / f"temperature_fits_{repr_mode}.csv")
    df = select_best_ogd(df)
    df = df[df['layer'].isin(layers)]
    llm_icl_df = load_llm_icl_metrics(model_alias, dataset)
    if llm_icl_df is not None:
        llm_icl_df = llm_icl_df[llm_icl_df['layer'].isin(layers)]
    plot_cog_mean_perf_bars(df, llm_icl_df, model_order,
                            file_path / f'cog_model_mean_perf_{repr_mode}.{PLOT_FORMAT}',
                            cmap_name=cmap_name, y_upper_lim=0.8)


def plot_lr_target_vs_final(model_order, file_path, layers=None, cmap_name='tab10'):
    """Bar chart comparing target vs final repr_mode for the LR axis."""
    dfs = []
    for repr_mode in ('target', 'final'):
        df = pd.read_csv(file_path / f"temperature_fits_{repr_mode}.csv")
        df = select_best_ogd(df)
        df = df[(df['axis'] == 'lr') & df['layer'].isin(layers)]
        df['repr_mode'] = repr_mode
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)

    present_models = [m for m in model_order if m in df['model'].unique()]
    df = df[df['model'].isin(present_models)].copy()
    df['model_display'] = df['model'].map(MODEL_DISPLAY)

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), sharey='row')
    order = [MODEL_DISPLAY[m] for m in present_models]

    for ax, (metric, title) in zip(axes, [('acc', 'Predicting LLM'), ('acc_true', 'Solving ICL Task')]):
        sns.barplot(data=df, x='model_display', y=metric, hue='repr_mode',
                    order=order, palette={'target': 'steelblue', 'final': 'coral'},
                    errorbar='ci', ax=ax)
        ax.set_xlabel('')
        ax.set_ylabel('ICL Accuracy' if metric == 'acc_true' else 'Predictive Accuracy')
        ax.set_title(title)
        ax.set_ylim(0.5, 0.8)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8])
        ax.legend(title='Repr', loc='best', framealpha=0.9)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=20, ha='center', fontsize=7)

    plt.tight_layout()
    output_path = file_path / f'lr_target_vs_final.{PLOT_FORMAT}'
    plt.savefig(output_path, **PLOT_PARAMS)
    plt.close()


def main(model: str, dataset: str):
    cfg = load_exp_cfg(model)

    save_dir = get_experiment_dir(cfg.model_name, cfg.model_name, dataset)
    output_dir = save_dir / "cog_models"
    os.makedirs(output_dir, exist_ok=True)

    store = ExperimentStore(save_dir)
    record_layers = store.record_layers.tolist()

    pc_numbers = cfg.all_pc_exp
    axes_names = get_axis_file_names(pc_numbers)

    set_mpl()

    for repr_mode in ('target', 'final'):
        cog_ds_path = output_dir / f"cog_logits_{repr_mode}"
        if OVERWRITE or not cog_ds_path.exists():
            run_cog_models_for_axes(axes_names, save_dir, record_layers, output_dir, repr_mode=repr_mode)
        else:
            print(f"Skipping run_cog_models_for_axes [{repr_mode}] (exists)")

        temp_csv = output_dir / f"temperature_fits_{repr_mode}.csv"
        if OVERWRITE or not temp_csv.exists():
            fit_temperatures_for_axes(axes_names, save_dir, output_dir, repr_mode=repr_mode)
        else:
            print(f"Skipping fit_temperatures_for_axes [{repr_mode}] (exists)")

        plot_cog_model_fit(COG_MODEL_ORDER, output_dir, model, dataset, layers=record_layers, repr_mode=repr_mode)
        plot_cog_model_mean_perf(COG_MODEL_ORDER, output_dir, model, dataset, layers=record_layers, repr_mode=repr_mode)

    plot_lr_target_vs_final(COG_MODEL_ORDER, output_dir, layers=record_layers)
    print(f"Plots saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3_4b")
    parser.add_argument("--dataset", default="commonsense")
    args = parser.parse_args()
    main(args.model, args.dataset)
