"""Summary plots: geometry and prediction metrics averaged across models×datasets.

Each summary function takes (models, datasets, name) and iterates the
cross-product: pass many models + one dataset to aggregate over models,
or one model + many datasets to aggregate over datasets.
"""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

from analysis.geometry import GEOMETRY_METRICS, METRIC_TITLES, _axis_colors, load_geometry_csvs, SNR_NO_BIAS
from analysis.cog_icl import select_best_ogd, plot_cog_paired_metric, load_llm_icl_metrics, COG_MODEL_ORDER
from analysis.plot_pred import get_metrics as _get_pred_metrics
from analysis.plotter import PLOT_PARAMS, set_mpl, plot_line_with_band, legend_handles
from configs.settings import get_experiment_dir, get_axis_display_names, axis_display_name, RESULTS_ROOT
from utils import load_exp_cfg, ExperimentStore
from typing import Callable

SMOOTH_WINDOW = 30
ALPHA = 0.1
SUMMARY_METRIC_TITLES = {**METRIC_TITLES, SNR_NO_BIAS: 'SNR'}
SUPP_GEOMETRY_METRICS = [
    SNR_NO_BIAS if metric == 'snr' else metric
    for metric in GEOMETRY_METRICS
]
ICL_ACCURACY = 'icl_accuracy'
SUPP_RECORD_METRICS = SUPP_GEOMETRY_METRICS
SUPP_TARGET_METRICS = SUPP_GEOMETRY_METRICS + [ICL_ACCURACY]
SUPP_METRIC_TITLES = {**SUMMARY_METRIC_TITLES, ICL_ACCURACY: 'ICL Accuracy'}
SUPP_GEOM_WINSOR_LIMITS = (0.10, 0.90)
ALL_MODELS = ['llama3_3b', 'llama3.1_8b', 'gemma3_4b', 'gemma3_12b', 'gemma3_27b', 'qwen3_4b', 'qwen35_27b']
ALL_DATASETS = ['commonsense', 'cola', 'sst2', 'justice', 'liar']
MODEL_FAMILIES = [
    ('llama3', [('llama3_3b', 3), ('llama3.1_8b', 8)]),
    ('gemma3', [('gemma3_4b', 4), ('gemma3_12b', 12), ('gemma3_27b', 27)]),
    ('qwen3', [('qwen3_4b', 4), ('qwen35_27b', 27)]),
]
MODEL_SIZE_METRICS = GEOMETRY_METRICS + ['acc']
MODEL_SIZE_TITLES = {
    **SUMMARY_METRIC_TITLES,
    'acc': 'ICL Accuracy',
}


def _resolve_experiment(model_alias: str, dataset: str) -> tuple:
    """Universal preamble: (cfg, self-experiment save_dir) for one model+dataset."""
    cfg = load_exp_cfg(model_alias)
    return cfg, get_experiment_dir(cfg.model_name, cfg.model_name, dataset)


def open_experiment(model_alias: str, dataset: str) -> SimpleNamespace | None:
    """Resolve a self-experiment's config, directory, and layer/axis labels.

    Used by the geometry loaders, which need the store's layer axes. Returns
    None when the experiment's metadata is absent. Exposes both layer axes:
      record_layers: the sampled layers; geometry CSVs are named by these
                     (self-experiment uses record layers as the target suffix).
      target_layers: prediction axis-2 layers from the store (all layers for
                     old data), used to index prediction metrics.
    """
    cfg, save_dir = _resolve_experiment(model_alias, dataset)
    if not (save_dir / 'metadata.npz').exists():
        return None
    store = ExperimentStore(save_dir)
    return SimpleNamespace(
        cfg=cfg,
        save_dir=save_dir,
        record_layers=store.record_layers.tolist(),
        target_layers=store.target_layers.tolist(),
        axes_display=get_axis_display_names(cfg.all_pc_exp),  # ['LR', 'PC1', ...]
    )


def collect(loader: Callable[[str, str], object | None], models: list[str],
            datasets: list[str], label: str) -> list:
    """Run loader over the models×datasets cross-product, keep non-None results.

    Iterates models-outer/datasets-inner (the order every call site already used,
    which fixes the row order of the downstream concat). Emits a uniform
    loaded/SKIP log per combo conveying model, dataset, and the given label.
    """
    results = []
    for model in models:
        for dataset in datasets:
            item = loader(model, dataset)
            if item is not None:
                results.append(item)
                print(f'  loaded {label}: {model} / {dataset}')
            else:
                print(f'  SKIP {label}: {model} / {dataset} (missing)')
    return results


def _load_geometry_for(model_alias: str, dataset: str, record_layer_pos: int) -> pd.DataFrame | None:
    """Load geometry CSVs for one model+dataset, filtered to one record_layer position.

    record_layer_pos: index into record_layers (2=mid, 4=final).
    Returns combined DataFrame or None if data is missing.
    """
    exp = open_experiment(model_alias, dataset)
    if exp is None or record_layer_pos >= len(exp.record_layers):
        return None
    record_layer = exp.record_layers[record_layer_pos]

    # Self-experiment geometry CSVs are suffixed by record layers (target == record here).
    combined = load_geometry_csvs(exp.save_dir, exp.axes_display, exp.record_layers,
                                  skip_missing=True, snr_no_bias=True)
    if combined is None:
        return None
    return combined[combined['record_layer'] == record_layer]


def _aggregate(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Compute mean and std of geometry metrics per (axis, n_examples)."""
    combined = pd.concat(dfs, ignore_index=True)
    metrics = GEOMETRY_METRICS + ['lr_accuracy']
    agg = combined.groupby(['axis', 'n_examples'])[metrics].agg(['mean', 'sem'])
    # Flatten MultiIndex columns: ('capacity_combined', 'mean') -> 'capacity_combined_mean'
    agg.columns = [f'{m}_{s}' for m, s in agg.columns]
    return agg.reset_index()


def _plot_summary(agg_df: pd.DataFrame, axes_list: list[str], save_path: Path,
                  smooth_window: int = SMOOTH_WINDOW, alpha: float = ALPHA):
    """4-subplot figure (capacity, radius, dimension, SNR) with mean ± std bands per axis."""
    metrics = GEOMETRY_METRICS
    n = len(metrics)
    fig, axs = plt.subplots(1, n, figsize=(2.2 * n + 0.3, 2))
    if n == 1:
        axs = [axs]

    colors = _axis_colors(axes_list)
    for ax, metric in zip(axs, metrics):
        for axis_name in axes_list:
            sub = agg_df[agg_df['axis'] == axis_name].sort_values('n_examples')
            if sub.empty:
                continue
            plot_line_with_band(ax, sub['n_examples'].values,
                                sub[f'{metric}_mean'].values, sub[f'{metric}_sem'].values,
                                color=colors[axis_name], smooth_window=smooth_window,
                                lw=1.5, alpha=0.8, band_alpha=alpha)
        ax.set_xlabel('# Examples')
        title = SUMMARY_METRIC_TITLES.get(metric, metric)
        ax.set_ylabel(title)
        ax.set_title(title)
        if metric == 'capacity_combined':
            ax.ticklabel_format(axis='y', style='scientific', scilimits=(-2, 2), useMathText=True)

    handles = legend_handles([colors[a] for a in axes_list])
    plt.tight_layout(rect=(0, 0, 0.85, 1))
    fig.legend(handles=handles, labels=axes_list, loc='center left',
               bbox_to_anchor=(0.835, 0.55), bbox_transform=fig.transFigure,
               fontsize=60 / len(axes_list))
    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def _load_geometry_layer_quantile_for(model_alias: str, dataset: str,
                                       vary: Literal['record', 'target']) -> pd.DataFrame | None:
    """Load geometry CSVs and label one layer axis by sampled-depth quantile.

    vary='record': keep all sampled record layers; lines are colored by record-layer quantile and
                   the task-defining target layer is averaged downstream.
    vary='target': fix the displayed record layer to the final sampled one; lines are colored by
                   target-layer quantile and behavioral ICL accuracy is attached.
    """
    exp = open_experiment(model_alias, dataset)
    if exp is None:
        return None
    record_layers = exp.record_layers

    # Self-experiment geometry CSVs are suffixed by record layers (target == record here).
    combined = load_geometry_csvs(exp.save_dir, exp.axes_display, record_layers,
                                  skip_missing=True, snr_no_bias=True)
    if combined is None:
        return None

    # 'record' keeps every sampled record layer as its own colored line;
    # 'target' fixes the displayed record layer so lines vary by target layer.
    if vary == 'record':
        combined = combined[combined['record_layer'].isin(record_layers)].copy()
    else:
        combined = combined[combined['record_layer'] == record_layers[-1]].copy()
    if combined.empty:
        return None

    vary_col = f'{vary}_layer'
    pos_map = {int(layer): i for i, layer in enumerate(record_layers)}
    quantiles = np.linspace(0, 1, len(record_layers))
    combined[f'{vary_col}_pos'] = combined[vary_col].map(pos_map).astype(int)
    combined[f'{vary_col}_quantile'] = combined[f'{vary_col}_pos'].map(
        {i: quantiles[i] for i in range(len(record_layers))}
    )
    combined['source_model'] = model_alias
    combined['source_dataset'] = dataset

    if vary == 'target':
        combined = _add_icl_accuracy_for_target_layers(
            combined, model_alias, dataset, exp.axes_display, exp.target_layers)
    return combined


def _add_icl_accuracy_for_target_layers(df: pd.DataFrame, model_alias: str, dataset: str,
                                        axes_display: list[str],
                                        prediction_target_layers: list[int]) -> pd.DataFrame:
    """Attach behavioral ICL accuracy using the same axis/target/n_examples keys."""
    df = df.copy()
    acc = _load_pred_metric(model_alias, dataset, 'acc')
    if acc is None:
        df[ICL_ACCURACY] = np.nan
        return df

    axis_to_idx = {axis: i for i, axis in enumerate(axes_display)}
    target_layer_to_idx = {
        int(layer): i for i, layer in enumerate(prediction_target_layers)
    }
    axis_idx = df['axis'].map(axis_to_idx).to_numpy()
    target_idx = df['target_layer'].map(target_layer_to_idx).to_numpy()
    sample_idx = df['n_examples'].astype(int).to_numpy() - 1

    values = np.full(len(df), np.nan, dtype=float)
    valid = (
        pd.notna(axis_idx)
        & pd.notna(target_idx)
        & (axis_idx >= 0)
        & (axis_idx < acc.shape[0])
        & (target_idx >= 0)
        & (target_idx < acc.shape[1])
        & (sample_idx >= 0)
        & (sample_idx < acc.shape[2])
    )
    rows = np.flatnonzero(valid)
    if len(rows):
        values[rows] = acc[
            axis_idx[rows].astype(int),
            target_idx[rows].astype(int),
            sample_idx[rows].astype(int),
        ]
    df[ICL_ACCURACY] = values
    return df


def _winsorize_geometry_metrics(df: pd.DataFrame, layer_pos_col: str,
                                limits=SUPP_GEOM_WINSOR_LIMITS) -> pd.DataFrame:
    """Clamp geometry metric tails within each source and displayed layer for robust summaries."""
    lower, upper = limits
    df = df.copy()
    group_cols = ['source_model', 'source_dataset', layer_pos_col]
    for metric in SUPP_GEOMETRY_METRICS:
        lo = df.groupby(group_cols)[metric].transform(lambda s: s.quantile(lower))
        hi = df.groupby(group_cols)[metric].transform(lambda s: s.quantile(upper))
        df[metric] = df[metric].clip(lower=lo, upper=hi)
    return df


def _aggregate_quantile_layers(dfs: list[pd.DataFrame], layer_prefix: str,
                               metrics: list[str],
                               winsorize: bool = True) -> pd.DataFrame:
    """Mean/SEM per displayed layer quantile and number of examples.

    This averages over model/dataset sources, axes, and any non-displayed layer
    still present in the loaded rows.
    """
    pos_col = f'{layer_prefix}_pos'
    quantile_col = f'{layer_prefix}_quantile'
    combined = pd.concat(dfs, ignore_index=True)
    if winsorize:
        combined = _winsorize_geometry_metrics(combined, pos_col)
    agg = combined.groupby([pos_col, quantile_col, 'n_examples'])[metrics].agg(
        ['mean', 'sem'])
    agg.columns = [f'{m}_{s}' for m, s in agg.columns]
    return agg.reset_index()


def _plot_layer_quantiles(agg_df: pd.DataFrame, save_path: Path, layer_prefix: str,
                          metrics: list[str],
                          legend_title: str, cmap_name: str,
                          smooth_window: int = SMOOTH_WINDOW, alpha: float = ALPHA):
    """Line color is displayed layer quantile."""
    pos_col = f'{layer_prefix}_pos'
    quantile_col = f'{layer_prefix}_quantile'
    layer_positions = sorted(agg_df[pos_col].unique())
    cmap = plt.get_cmap(cmap_name)
    colors = {
        pos: cmap(i / max(len(layer_positions) - 1, 1))
        for i, pos in enumerate(layer_positions)
    }

    fig, axs = plt.subplots(1, len(metrics), figsize=(2.2 * len(metrics) + 0.3, 2))
    if len(metrics) == 1:
        axs = [axs]

    for ax, metric in zip(axs, metrics):
        for pos in layer_positions:
            sub = agg_df[agg_df[pos_col] == pos].sort_values('n_examples')
            plot_line_with_band(ax, sub['n_examples'].values,
                                sub[f'{metric}_mean'].values, sub[f'{metric}_sem'].values,
                                color=colors[pos], smooth_window=smooth_window,
                                lw=1.5, alpha=0.85, band_alpha=alpha)
        ax.set_xlabel('# Examples')
        title = SUPP_METRIC_TITLES.get(metric, metric)
        ax.set_ylabel(title)
        ax.set_title(title)
        if metric == 'capacity_combined':
            ax.ticklabel_format(axis='y', style='scientific', scilimits=(-2, 2), useMathText=True)

    labels = []
    for pos in layer_positions:
        q = agg_df[agg_df[pos_col] == pos][quantile_col].iloc[0]
        labels.append(f'{q:.2f} quantile')
    handles = legend_handles([colors[pos] for pos in layer_positions])

    plt.tight_layout(rect=(0, 0, 0.85, 1))
    legend = fig.legend(handles=handles, labels=labels, title=legend_title, loc='center left',
               bbox_to_anchor=(0.835, 0.55), bbox_transform=fig.transFigure,
               fontsize=7)
    legend.get_title().set_fontsize(7)
    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


_SUPP_QUANTILE_CONFIG = {
    'record': (SUPP_RECORD_METRICS, 'Record Layer', 'plasma'),
    'target': (SUPP_TARGET_METRICS, 'Target Layer', 'rainbow'),
}


def geometry_layer_quantile_supp(models: list[str], datasets: list[str], name: str,
                                  save_dir: Path, fmt: str, *,
                                  vary: Literal['record', 'target']):
    """Supplementary geometry plot colored by quantile of the varying layer axis."""
    metrics, legend_title, cmap_name = _SUPP_QUANTILE_CONFIG[vary]
    dfs = collect(lambda m, d: _load_geometry_layer_quantile_for(m, d, vary),
                  models, datasets, f'supp {vary} metrics')
    if not dfs:
        print(f'No supplementary {vary}-layer metrics data for {name}')
        return

    os.makedirs(save_dir, exist_ok=True)
    layer_col = f'{vary}_layer'
    agg = _aggregate_quantile_layers(dfs, layer_col, metrics)
    path = save_dir / f'{layer_col}_by_examples_metrics_{name}.{fmt}'
    _plot_layer_quantiles(agg, path, layer_col, metrics, legend_title, cmap_name)
    print(f'Saved: {path}')


def _load_pred_metric(model_alias: str, dataset: str, key: str = 'acc') -> np.ndarray | None:
    """Load a prediction metric for one model+dataset, averaged over experiments.

    Requires prediction_results.pkl; returns None if missing.
    Returns shape (n_axes, n_layers, n_samples).
    """
    cfg, save_dir = _resolve_experiment(model_alias, dataset)
    cache = save_dir / 'prediction_results.pkl'
    if not cache.exists():
        return None
    pcs = [-1] + cfg.all_pc_exp
    metrics = _get_pred_metrics(pcs, save_dir, n_exp=100, n_sample=cfg.n_icl_examples_report)
    return metrics[key].mean(axis=2)  # avg over experiments → (n_axes, n_layers, n_samples)


def _plot_pred_summary(observations: np.ndarray, axes_list: list[str], save_path: Path,
                       ylabel: str = 'ICL Accuracy',
                       smooth_window: int = SMOOTH_WINDOW, alpha: float = ALPHA):
    """Prediction metric vs # examples with mean ± SEM bands per axis.

    observations: (n_axes, n_observations, n_samples) — each observation is one
    (model-or-dataset, layer) combination.
    """
    n_axes, n_obs, n_samples = observations.shape
    mean = observations.mean(axis=1)
    sem = observations.std(axis=1) / np.sqrt(n_obs)

    colors = _axis_colors(axes_list)
    fig, ax = plt.subplots(figsize=(3, 2))
    x = np.arange(1, 1 + n_samples)
    for i, name in enumerate(axes_list):
        plot_line_with_band(ax, x, mean[i], sem[i], color=colors[name],
                            smooth_window=smooth_window, lw=0.7, band_alpha=alpha)
    ax.set_xlabel('Number of Examples')
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))

    handles = legend_handles([colors[a] for a in axes_list])
    plt.tight_layout(rect=(0, 0, 0.85, 1))
    fig.legend(handles=handles, labels=axes_list, loc='center left',
               bbox_to_anchor=(0.82, 0.6), bbox_transform=fig.transFigure,
               fontsize=60 / n_axes)
    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def _select_prediction_layer_quantiles(arr: np.ndarray, n_layers: int = 5) -> np.ndarray:
    """Select evenly spaced target-layer positions from a prediction metric array.

    Some cached runs store only the sampled five target layers, while older runs
    store all layers. Selecting positions from the saved layer axis gives a
    consistent five-quantile view in both cases.
    """
    layer_indices = np.linspace(0, arr.shape[1] - 1, n_layers, dtype=int)
    return arr[:, layer_indices, :]


def _plot_pred_layer_quantile_summary(observations_by_quantile: list[np.ndarray],
                                      axes_list: list[str], save_path: Path,
                                      ylabel: str = 'ICL Accuracy',
                                      smooth_window: int = SMOOTH_WINDOW,
                                      alpha: float = ALPHA):
    """Prediction metric vs # examples, split into five target-layer quantile panels.

    observations_by_quantile contains five arrays with shape
    (n_axes, n_observations, n_samples). Each observation is one source
    model/dataset after selecting the corresponding saved target-layer quantile.
    """
    quantiles = np.linspace(0, 1, len(observations_by_quantile))
    n_axes, _, n_samples = observations_by_quantile[0].shape
    x = np.arange(1, 1 + n_samples)
    colors = _axis_colors(axes_list)

    fig, axs = plt.subplots(1, len(quantiles), figsize=(1.75 * len(quantiles), 1.9),
                            sharex=True, sharey=True)
    if len(quantiles) == 1:
        axs = [axs]

    for q, observations, ax in zip(quantiles, observations_by_quantile, axs):
        mean = observations.mean(axis=1)
        sem = observations.std(axis=1, ddof=1) / np.sqrt(observations.shape[1])
        for i, axis_name in enumerate(axes_list):
            plot_line_with_band(ax, x, mean[i], sem[i], color=colors[axis_name],
                                smooth_window=smooth_window, lw=0.75, band_alpha=alpha)
        ax.set_title(f'Layer quantile {q:.2g}')
        ax.set_xlabel('# Examples')
        ax.grid(alpha=0.2, lw=0.4)

    axs[0].set_ylabel(ylabel)
    axs[0].yaxis.set_major_locator(plt.MultipleLocator(0.1))

    handles = legend_handles([colors[a] for a in axes_list])
    plt.tight_layout(rect=(0, 0, 0.90, 1))
    fig.legend(handles=handles, labels=axes_list, loc='center left',
               bbox_to_anchor=(0.895, 0.55), bbox_transform=fig.transFigure,
               fontsize=60 / n_axes)
    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def _pred_metric_summary(models: list[str], datasets: list[str], name: str,
                         key: str, ylabel: str, save_dir: Path, fmt: str):
    """Plot a prediction metric averaged over target layers & given models×datasets."""
    axes_list = get_axis_display_names(load_exp_cfg(models[0]).all_pc_exp)

    obs = collect(lambda m, d: _load_pred_metric(m, d, key), models, datasets, key)
    if not obs:
        print(f'No {key} data for {name}')
        return

    min_s = min(a.shape[2] for a in obs)
    observations = np.concatenate([a[:, :, :min_s] for a in obs], axis=1)
    _plot_pred_summary(observations, axes_list,
                       save_dir / f'pred_{key}_{name}.{fmt}', ylabel=ylabel)
    print(f'Saved {key}: {name} ({len(obs)} sources)')


def _pred_metric_layer_quantile_summary(models: list[str], datasets: list[str], name: str,
                                        key: str, ylabel: str, save_dir: Path,
                                        fmt: str):
    """Plot a prediction metric split by five target-layer quantile panels."""
    axes_list = get_axis_display_names(load_exp_cfg(models[0]).all_pc_exp)

    obs_by_quantile = [[] for _ in range(5)]
    for model in models:
        for dataset in datasets:
            arr = _load_pred_metric(model, dataset, key)
            if arr is None:
                print(f'  SKIP {key} layer quantiles: {model} / {dataset} (missing)')
                continue
            selected = _select_prediction_layer_quantiles(arr)
            for i in range(selected.shape[1]):
                obs_by_quantile[i].append(selected[:, i])
            print(f'  loaded {key} layer quantiles: {model} / {dataset}')

    if not obs_by_quantile[0]:
        print(f'No {key} layer-quantile data for {name}')
        return

    min_s = min(obs.shape[1] for obs_list in obs_by_quantile for obs in obs_list)
    observations_by_quantile = [
        np.stack([obs[:, :min_s] for obs in obs_list], axis=1)
        for obs_list in obs_by_quantile
    ]
    _plot_pred_layer_quantile_summary(
        observations_by_quantile,
        axes_list,
        save_dir / f'pred_{key}_{name}_labeling_layers.{fmt}',
        ylabel=ylabel,
    )
    print(f'Saved {key} layer quantiles: {name} ({len(obs_by_quantile[0])} sources)')


def geometry_summary(models: list[str], datasets: list[str], name: str, save_dir: Path, fmt: str):
    """Geometry plots averaged over target layers & given models×datasets. Mid and final record layers."""
    axes_list = get_axis_display_names(load_exp_cfg(models[0]).all_pc_exp)

    for pos, label in [(2, 'mid'), (4, 'final')]:
        dfs = collect(lambda m, d: _load_geometry_for(m, d, pos),
                      models, datasets, f'record={label}')
        if not dfs:
            print(f'No data for {name} record={label}')
            continue
        agg = _aggregate(dfs)
        _plot_summary(agg, axes_list, save_dir / f'axes_by_examples_geom_{name}_record{label}.{fmt}')
        print(f'Saved: {name} record={label} ({len(dfs)} sources)')


def _load_corr_csv(model_alias: str, dataset: str) -> pd.DataFrame | None:
    """Load geometry_accuracy_correlations.csv for one model+dataset."""
    _, save_dir = _resolve_experiment(model_alias, dataset)
    csv_path = save_dir / 'geometry' / 'geometry_accuracy_correlations.csv'
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def _fisher_z_combine(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine correlation tables via Fisher's z-method.

    For each (subset, metric), transforms r→z=arctanh(r), computes
    weighted average z (weights = n_i - 3), then converts back to r
    and derives a combined p-value from the normal distribution.
    """
    combined = pd.concat(dfs, ignore_index=True)
    combined['z'] = np.arctanh(combined['r'].clip(-0.9999, 0.9999))
    combined['w'] = combined['n'] - 3

    rows = []
    for (subset, metric), g in combined.groupby(['subset', 'metric']):
        w = g['w'].values
        z = g['z'].values
        z_mean = np.average(z, weights=w)
        z_test = z_mean * np.sqrt(w.sum())
        p = 2 * norm.sf(np.abs(z_test))
        rows.append({
            'subset': subset, 'metric': metric,
            'r': np.tanh(z_mean), 'p': p,
            'n_total': int(g['n'].sum()), 'k': len(g),
        })
    return pd.DataFrame(rows)


def corr_summary(models: list[str], datasets: list[str], name: str, save_dir: Path):
    """Aggregate geometry–accuracy correlations via Fisher z-method."""
    dfs = collect(_load_corr_csv, models, datasets, 'corr')
    if not dfs:
        print(f'No correlation data for {name}')
        return
    result = _fisher_z_combine(dfs)
    out = save_dir / f'corr_aggregate_{name}.csv'
    result.to_csv(out, index=False)
    print(f'Saved: {out} ({len(dfs)} sources)')


def _geometry_scalar_for_model(model_alias: str, datasets: list[str]) -> dict | None:
    """Return geometry averaged across axes, layers, examples, and datasets."""
    rows = []
    for dataset in datasets:
        df = _load_geometry_layer_quantile_for(model_alias, dataset, 'record')
        if df is None:
            print(f'  SKIP geometry scalar: {model_alias} / {dataset} (missing)')
            continue
        rows.append(df[GEOMETRY_METRICS].mean().to_dict())
        print(f'  loaded geometry scalar: {model_alias} / {dataset}')
    if not rows:
        return None
    return pd.DataFrame(rows).mean().to_dict()


def _prediction_scalar_for_model(model_alias: str, datasets: list[str]) -> float | None:
    """Return accuracy averaged across axes, layers, experiments, examples, and datasets."""
    values = []
    for dataset in datasets:
        arr = _load_pred_metric(model_alias, dataset, 'acc')
        if arr is None:
            print(f'  SKIP acc scalar: {model_alias} / {dataset} (missing)')
            continue
        values.append(float(arr.mean()))
        print(f'  loaded acc scalar: {model_alias} / {dataset}')
    if not values:
        return None
    return float(np.mean(values))


def _collect_model_size_summary(
        families: list[tuple[str, list[tuple[str, float]]]],
        datasets: list[str]) -> pd.DataFrame:
    """Build one scalar row per model for parameter-scaling summary plots."""
    records = []
    for family, models in families:
        for model_alias, params_b in models:
            geom = _geometry_scalar_for_model(model_alias, datasets)
            acc = _prediction_scalar_for_model(model_alias, datasets)
            if geom is None or acc is None:
                print(f'  SKIP model-size point: {model_alias} (need geometry and acc)')
                continue
            records.append({
                'family': family,
                'model': model_alias,
                'params_b': params_b,
                **geom,
                'acc': acc,
            })
    return pd.DataFrame.from_records(records)


def _plot_model_size_summary(df: pd.DataFrame, save_path: Path):
    """3 family rows × 5 metric columns; x-axis is parameter count in billions."""
    families = [family for family, _ in MODEL_FAMILIES if family in set(df['family'])]
    n_rows, n_cols = len(families), len(MODEL_SIZE_METRICS)
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(1.8 * n_cols, 1.5 * n_rows),
                            squeeze=False, sharex='row')

    for i_row, family in enumerate(families):
        family_df = df[df['family'] == family].sort_values('params_b')
        x = family_df['params_b'].to_numpy()
        for i_col, metric in enumerate(MODEL_SIZE_METRICS):
            ax = axs[i_row, i_col]
            y = family_df[metric].to_numpy()
            ax.plot(x, y, lw=0.8, ls='--', color='steelblue', alpha=0.5)
            ax.scatter(x, y, s=18, color='steelblue', alpha=1.0, zorder=3)
            for _, row in family_df.iterrows():
                ax.annotate(row['model'].split('_')[-1], (row['params_b'], row[metric]),
                            textcoords='offset points', xytext=(-3, 4),
                            ha='center', fontsize=7)
            if i_row == 0:
                ax.set_title(MODEL_SIZE_TITLES.get(metric, metric))
            if i_col == 0:
                ax.set_ylabel(family, rotation=0, fontsize=ax.yaxis.label.get_size() + 1,
                              ha='right', va='center')
            if i_row == n_rows - 1:
                ax.set_xlabel('Parameters (B)')
            if metric == 'capacity_combined':
                ax.ticklabel_format(axis='y', style='scientific', scilimits=(-2, 2), useMathText=True)
            ax.grid(alpha=0.2, lw=0.5)

    plt.tight_layout()
    plt.savefig(save_path, **PLOT_PARAMS)
    plt.close()


def model_size_summary(families: list[tuple[str, list[tuple[str, float]]]],
                       datasets: list[str], name: str, save_dir: Path, fmt: str):
    """Plot model-family scaling of geometry metrics and prediction accuracy."""
    os.makedirs(save_dir, exist_ok=True)
    df = _collect_model_size_summary(families, datasets)
    if df.empty:
        print(f'No model-size summary data for {name}')
        return
    csv_path = save_dir / f'model_size_metrics_{name}.csv'
    fig_path = save_dir / f'model_size_metrics_{name}.{fmt}'
    df.to_csv(csv_path, index=False)
    _plot_model_size_summary(df, fig_path)
    print(f'Saved: {fig_path}')
    print(f'Saved: {csv_path}')


# ---------------------------------------------------------------------------
# Cognitive model summary (bar plots averaged across models or datasets)
# ---------------------------------------------------------------------------

def _load_cog_fits(model_alias: str, dataset: str,
                    repr_mode: str = 'final') -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load temperature_fits CSV and the canonical LLM-ICL accuracy.

    Returns (cog_df, llm_icl_df) — either can be None if missing.
    llm_icl_df has columns ['axis', 'layer', 'acc'] with mean acc per (axis, layer),
    loaded from prediction_results.pkl via cog_icl.load_llm_icl_metrics.
    """
    _, save_dir = _resolve_experiment(model_alias, dataset)
    csv_path = save_dir / 'cog_models' / f'temperature_fits_{repr_mode}.csv'
    if not csv_path.exists():
        return None, None
    cog_df = select_best_ogd(pd.read_csv(csv_path))
    llm_icl_df = load_llm_icl_metrics(model_alias, dataset)
    return cog_df, llm_icl_df


def _load_cog_group(models: list[str], datasets: list[str],
                     repr_mode: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load and concatenate cog + LLM-ICL data for one models×datasets group."""
    cog_dfs, llm_dfs = [], []
    for model in models:
        for dataset in datasets:
            cog_df, llm_df = _load_cog_fits(model, dataset, repr_mode)
            if cog_df is not None:
                cog_dfs.append(cog_df)
                print(f'  loaded cog: {model} / {dataset}')
                if llm_df is not None:
                    llm_dfs.append(llm_df)
            else:
                print(f'  SKIP cog: {model} / {dataset} (missing)')
    if not cog_dfs:
        return None, None
    combined_cog = pd.concat(cog_dfs, ignore_index=True)
    combined_llm = pd.concat(llm_dfs, ignore_index=True) if llm_dfs else None
    return combined_cog, combined_llm


def _load_cog_groups(groups, repr_mode):
    """Load cog data for all groups, return (cog_dfs, llm_dfs, labels) or None on failure."""
    cog_dfs, llm_dfs, labels = [], [], []
    for models, datasets, label in groups:
        cog_df, llm_df = _load_cog_group(models, datasets, repr_mode)
        if cog_df is None:
            print(f'No cog data for group "{label}", skipping')
            return None
        cog_dfs.append(cog_df)
        llm_dfs.append(llm_df)
        labels.append(label)
    return cog_dfs, llm_dfs, labels


def plot_cog_fit(groups: list[tuple[list[str], list[str], str]],
                 save_dir: Path, fmt: str, repr_mode: str = 'final',
                 y_upper=None):
    """Cog model predictive accuracy (fit) figure with one panel per group."""
    loaded = _load_cog_groups(groups, repr_mode)
    if loaded is None:
        return
    cog_dfs, llm_dfs, labels = loaded
    path = save_dir / f'cog_fit_{repr_mode}.{fmt}'
    plot_cog_paired_metric(cog_dfs, llm_dfs, labels, 'acc', 'Predictive Accuracy',
                           COG_MODEL_ORDER, path, y_upper_lim=y_upper)
    print(f'Saved {path.name}')


def plot_cog_perf(groups: list[tuple[list[str], list[str], str]],
                  save_dir: Path, fmt: str, repr_mode: str = 'final',
                  y_upper=None):
    """Cog model true accuracy (perf) figure with one panel per group."""
    loaded = _load_cog_groups(groups, repr_mode)
    if loaded is None:
        return
    cog_dfs, llm_dfs, labels = loaded
    path = save_dir / f'cog_perf_{repr_mode}.{fmt}'
    plot_cog_paired_metric(cog_dfs, llm_dfs, labels, 'acc_true', 'ICL Accuracy',
                           COG_MODEL_ORDER, path, y_upper_lim=y_upper)
    print(f'Saved {path.name}')


if __name__ == '__main__':
    set_mpl()
    save_dir = RESULTS_ROOT / 'summary'
    os.makedirs(save_dir, exist_ok=True)

    # geometry_summary(ALL_MODELS, ['commonsense'], 'commonsense', save_dir, 'pdf')
    # geometry_summary(['qwen3_4b'], ALL_DATASETS, 'qwen3_4b', save_dir, 'pdf')
    # _pred_metric_summary(ALL_MODELS, ['commonsense'], 'commonsense', 'acc', 'ICL Accuracy', save_dir, 'svg')
    # _pred_metric_summary(['qwen3_4b'], ALL_DATASETS, 'qwen3_4b', 'acc', 'ICL Accuracy', save_dir, 'svg')
    _pred_metric_layer_quantile_summary(ALL_MODELS, ['commonsense'], 'commonsense', 'acc', 'ICL Accuracy', save_dir, 'pdf')
    _pred_metric_layer_quantile_summary(['qwen3_4b'], ALL_DATASETS, 'qwen3_4b', 'acc', 'ICL Accuracy', save_dir, 'pdf')
    # _pred_metric_summary(ALL_MODELS, ['commonsense'], 'commonsense', 'entropy', 'Entropy', save_dir, 'svg')
    # _pred_metric_summary(['qwen3_4b'], ALL_DATASETS, 'qwen3_4b', 'entropy', 'Entropy', save_dir, 'svg')
    # corr_summary(ALL_MODELS, ['commonsense'], 'commonsense', save_dir)
    # corr_summary(['qwen3_4b'], ALL_DATASETS, 'qwen3_4b', save_dir)
    model_size_summary(MODEL_FAMILIES, ['commonsense'], 'commonsense', save_dir, 'pdf')
    cog_groups = [
        (ALL_MODELS, ['commonsense'], 'Across Models'),
        (['qwen3_4b'], ALL_DATASETS, 'Across Datasets'),
    ]
    plot_cog_fit(cog_groups, save_dir, 'pdf', y_upper=0.72)
    plot_cog_perf(cog_groups, save_dir, 'pdf', y_upper=0.62)
