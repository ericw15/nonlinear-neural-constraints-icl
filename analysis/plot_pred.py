import numpy as np
import os
from joblib import load
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from configs.settings import get_experiment_dir, axis_file_name, axis_display_name, OVERWRITE
from utils import load_exp_cfg, safe_dump, format_pvalue, ExperimentStore
from analysis.plotter import PLOT_PARAMS, set_mpl, plot_line_with_band, legend_handles


def cross_entropy(probs, true_labels, label_offset=0, eps=1e-8):
    """Compute -log(p[true_label]). probs: (n_rows, n_samples, n_classes), true_labels: (n_rows, n_samples)."""
    true_idx = (true_labels - label_offset).astype(int)
    row_idx = np.arange(probs.shape[0])[:, None]
    sample_idx = np.arange(probs.shape[1])[None, :]
    true_probs = probs[row_idx, sample_idx, true_idx]
    return -np.log(np.clip(true_probs, eps, 1.0))


def logits_entropy(probs, eps=1e-8):
    """Compute Shannon entropy -sum(p * log(p)) over last axis."""
    probs_clipped = np.clip(probs, eps, 1 - eps)
    return -np.sum(probs_clipped * np.log(probs_clipped), axis=-1)


def get_metrics(pcs, save_dir, n_exp=100, n_sample=600):
    """Load per-axis npz scores, compute (acc, ce_loss, entropy) arrays per axis/layer/exp.

    Returns cached results from disk if available and overwrite is False.
    Scores arrays have shape (n_exp, 2, n_layers, n_examples, ...).
    Averages over flip dimension (axis 1) per experiment.
    """
    cache_path = save_dir / 'prediction_results.pkl'
    if not OVERWRITE and cache_path.exists():
        return load(cache_path)

    store = ExperimentStore(save_dir)

    # Infer n_layers from first axis
    first_axis = axis_file_name(pcs[0])
    first_scores = store.scores(first_axis)
    n_layers = first_scores['all_example_est_probs'].shape[2]
    del first_scores

    acc = np.zeros((len(pcs), n_layers, n_exp, n_sample))
    ce_loss = np.zeros((len(pcs), n_layers, n_exp, n_sample))
    entropy = np.zeros((len(pcs), n_layers, n_exp, n_sample))

    for i_pc, pc_number in enumerate(pcs):
        axis_name = axis_file_name(pc_number)
        scores = store.scores(axis_name)
        probs = scores['all_example_est_probs']   # (n_exp, 2, n_layers, n_examples, 2)
        labels = scores['label_scores']            # (n_exp, 2, n_layers, n_examples) — shown labels

        for i_layer in range(n_layers):
            # Use actual experiment count (data may have fewer than requested)
            actual_n_exp = min(n_exp, probs.shape[0])
            layer_probs = probs[:actual_n_exp, :, i_layer]    # (actual_n_exp, 2, n_examples, 2)
            layer_labels = labels[:actual_n_exp, :, i_layer]  # (actual_n_exp, 2, n_examples)

            n_true = min(layer_probs.shape[2], n_sample)
            layer_probs = layer_probs[:, :, :n_true]
            layer_labels = layer_labels[:, :, :n_true]

            # Reshape (actual_n_exp, 2, ...) → treat each (exp, flip) as a row, then average over flips
            flat_probs = layer_probs.reshape(-1, n_true, 2)    # (actual_n_exp*2, n_true, 2)
            flat_labels = layer_labels.reshape(-1, n_true)     # (actual_n_exp*2, n_true)

            pred = flat_probs.argmax(axis=-1)
            correct = (pred == flat_labels).astype(float)
            ce = cross_entropy(flat_probs, flat_labels)
            ent = logits_entropy(flat_probs)

            # Reshape back and average over flip dim
            correct = correct.reshape(actual_n_exp, 2, n_true).mean(axis=1)  # (actual_n_exp, n_true)
            ce = ce.reshape(actual_n_exp, 2, n_true).mean(axis=1)
            ent = ent.reshape(actual_n_exp, 2, n_true).mean(axis=1)

            acc[i_pc, i_layer, :actual_n_exp, :n_true] = correct
            ce_loss[i_pc, i_layer, :actual_n_exp, :n_true] = ce
            entropy[i_pc, i_layer, :actual_n_exp, :n_true] = ent

    n_zeros = (ce_loss == 0).sum()
    print(f"{n_zeros} of {ce_loss.size} data are zeros ({100 * n_zeros / ce_loss.size:.1f}%)")
    data = {'acc': acc, 'ce_loss': ce_loss, 'entropy': entropy, 'pcs': pcs, 'target_layers': store.target_layers}
    safe_dump(data, cache_path)
    print(f"Saved metrics to {cache_path}")
    return data


def plot_pred_metrics(data, labels, save_dir, colors, metric_name, fig_format='svg',
                      smooth_window=30, ylim=None, label_fmt='{}'):
    """Plot metric vs number of examples, averaged over axes 1 and 2.

    Args:
        data: (n_lines, n_dim1, n_exp, n_samples) - averages over dim1 and dim2
        labels: list of labels for each line (axis 0)
        label_fmt: format string for legend labels
    """
    n_lines, n_dim1, n_exp, n_samples = data.shape
    mean = np.mean(data, axis=(1, 2))
    sem = np.std(data, axis=(1, 2), ddof=1) / np.sqrt(n_dim1 * n_exp)

    fig, ax = plt.subplots(figsize=(3, 2))
    x = np.arange(1, 1 + n_samples)
    for i, color in enumerate(colors):
        plot_line_with_band(ax, x, mean[i], sem[i], color=color,
                            smooth_window=smooth_window, lw=0.7, band_alpha=0.2)

    ax.set_xlabel('Number of Examples')
    ax.set_ylabel(metric_name)
    if ylim:
        ax.set_ylim(ylim)

    plt.tight_layout(rect=(0, 0, 0.85, 1))
    fig.legend(handles=legend_handles(colors, [label_fmt.format(l) for l in labels]), loc='center left',
               bbox_to_anchor=(0.82, 0.6), bbox_transform=fig.transFigure, fontsize=60 / n_lines)
    plt.savefig(f'{save_dir}/{metric_name.lower().replace("-", "_")}.{fig_format}', **PLOT_PARAMS)
    plt.close()


def plot_pred_layer_metrics(data, labels, save_dir, colors, metric_name, fig_format='svg',
                            smooth_window=30, ylim=None, label_fmt='{}', layer_labels=None):
    """Plot metric vs number of examples for each layer.

    layer_labels: optional list of display names per layer (axis 1). If None, uses 'Layer 0', 'Layer 1', ...
    """
    n_lines, n_layers, n_exp, n_samples = data.shape
    mean = np.mean(data, axis=2)
    n_cols, n_rows = 6, (n_layers + 5) // 6

    fig, ax = plt.subplots(n_rows, n_cols, figsize=(6, 1.2 * n_rows), sharey=True, sharex=True)
    if n_rows == 1:
        ax = ax[np.newaxis, :]  # ensure 2D indexing
    x = np.arange(1, 1 + n_samples)
    for i, color in enumerate(colors):
        for j in range(n_layers):
            row, col = j // n_cols, j % n_cols
            plot_line_with_band(ax[row, col], x, mean[i, j], color=color,
                                smooth_window=smooth_window, lw=0.5)
            ax[row, col].set_xlim(0.9, n_samples)
            title = layer_labels[j] if layer_labels is not None else f'Layer {j}'
            ax[row, col].set_title(title, fontsize=7)
            if ylim:
                ax[row, col].set_ylim(ylim)
            if i == 0 and col == 0:
                ax[row, col].set_ylabel(metric_name, fontsize=7)

    for idx in range(n_layers, n_rows * n_cols):
        ax[idx // n_cols, idx % n_cols].axis('off')

    fig.legend(handles=legend_handles(colors, [label_fmt.format(l) for l in labels]), loc='center left',
               bbox_to_anchor=(0.7, 0.1), ncol=2, fontsize=8, bbox_transform=fig.transFigure)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/layers_{metric_name.lower().replace("-", "_")}.{fig_format}', **PLOT_PARAMS)
    plt.close()


def plot_acc_vs_entropy(acc, entropy, selected_layers, fig_dir, fig_format='png'):
    # Average over experiments (axis 2)
    acc_mean = np.mean(acc, axis=2)  # (n_pcs, n_layers, n_sample)
    entropy_mean = np.mean(entropy, axis=2)

    acc_agg = acc_mean[:, selected_layers, :].flatten()
    ent_agg = entropy_mean[:, selected_layers, :].flatten()

    r, p = pearsonr(ent_agg, acc_agg)
    slope, intercept = np.polyfit(ent_agg, acc_agg, 1)

    fig, ax = plt.subplots(figsize=(3, 2.5), dpi=300)
    ax.scatter(ent_agg, acc_agg, alpha=0.2, s=1.5, c='steelblue')
    x_line = np.array([ent_agg.min(), ent_agg.max()])
    ax.plot(x_line, slope * x_line + intercept, 'r-', lw=1.5, label='fit')
    ax.set_xlabel('Entropy')
    ax.set_ylabel('Accuracy')
    ax.text(0.95, 0.95, f'r = {r:.3f}\n{format_pvalue(p)}', transform=ax.transAxes, fontsize=8,
            ha='right', va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7, edgecolor='none'))
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/acc_vs_ent_all_layers.{fig_format}', **PLOT_PARAMS)
    plt.close()


def main(model: str, dataset: str):
    set_mpl()
    fig_format = 'png'
    model_s = model_e = model

    cfg = load_exp_cfg(model_s)
    cfg_e = load_exp_cfg(model_e)
    save_dir = get_experiment_dir(cfg.model_name, cfg_e.model_name, dataset)
    fig_dir = save_dir / "prediction"
    os.makedirs(fig_dir, exist_ok=True)
    cmap = plt.get_cmap('viridis')
    n_exp = 100
    n_sample = cfg_e.n_icl_examples_report

    pcs = cfg.all_pc_exp
    pc_positions = np.linspace(1, 0, len(pcs))
    colors = [cmap(p) for p in pc_positions]
    pcs = [-1] + pcs  # add one for lr
    colors = ['red'] + colors

    metrics = get_metrics(pcs, save_dir, n_exp=n_exp, n_sample=n_sample)
    acc, ce_loss, entropy = metrics['acc'], metrics['ce_loss'], metrics['entropy']
    n_layers = acc.shape[1]
    target_layers = metrics.get('target_layers', np.arange(n_layers))
    layer_labels = [f'Layer {tl}' for tl in target_layers]
    pc_labels = [axis_display_name(pc) for pc in pcs]

    plot_pred_metrics(acc, pc_labels, fig_dir, colors, 'Accuracy', fig_format, ylim=(0.5, 0.82))
    plot_pred_metrics(ce_loss, pc_labels, fig_dir, colors, 'Loss', fig_format, ylim=(0.4, 1))
    plot_pred_metrics(entropy, pc_labels, fig_dir, colors, 'Entropy', fig_format)
    plot_pred_layer_metrics(acc, pc_labels, fig_dir, colors, 'Accuracy', fig_format,
                            ylim=(0.45, 1), layer_labels=layer_labels)
    plot_pred_layer_metrics(entropy, pc_labels, fig_dir, colors, 'Entropy', fig_format,
                            layer_labels=layer_labels)
    plot_acc_vs_entropy(acc, entropy, list(range(n_layers)), fig_dir, 'png')

    # Subset plot: 12 evenly-spaced layers if enough, otherwise all target layers
    n_plot_layers = min(12, n_layers)
    layer_indices = np.linspace(0, n_layers - 1, n_plot_layers, dtype=int)
    layer_cmap = plt.get_cmap('plasma')
    layer_colors = [layer_cmap(i / max(n_plot_layers - 1, 1)) for i in range(n_plot_layers)]
    layers_fig_dir = fig_dir / "layers"
    os.makedirs(layers_fig_dir, exist_ok=True)
    subset_layer_labels = [int(target_layers[i]) for i in layer_indices]
    plot_pred_metrics(acc[:, layer_indices].transpose(1, 0, 2, 3), subset_layer_labels, layers_fig_dir, layer_colors,
                      'Accuracy', fig_format, ylim=(0.5, 0.72), label_fmt='Layer {}', smooth_window=50)
    plot_pred_metrics(entropy[:, layer_indices].transpose(1, 0, 2, 3), subset_layer_labels, layers_fig_dir, layer_colors,
                      'Entropy', fig_format, label_fmt='Layer {}')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama3.1_8b")
    parser.add_argument("--dataset", default="commonsense")
    args = parser.parse_args()
    main(args.model, args.dataset)
