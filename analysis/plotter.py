import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from scipy.ndimage import uniform_filter1d


PLOT_PARAMS = {
    "dpi": 300,
    "bbox_inches": 'tight',
    "pad_inches": 0.1,
}


def smooth(arr, window, axis=-1):
    """Uniform-filter smoothing; pass-through when window <= 1 or arr is no longer than the window."""
    if window <= 1 or arr.shape[axis] <= window:
        return arr
    return uniform_filter1d(arr, window, axis=axis)


def plot_line_with_band(ax, x, mean, sem=None, *, color, smooth_window=1,
                        lw=1.5, alpha=0.9, band_alpha=0.2, edgecolor='none'):
    """Plot a smoothed mean line with an optional ±sem band."""
    mean = smooth(mean, smooth_window)
    ax.plot(x, mean, color=color, lw=lw, alpha=alpha)
    if sem is not None:
        sem = smooth(sem, smooth_window)
        ax.fill_between(x, mean - sem, mean + sem,
                        color=color, alpha=band_alpha, edgecolor=edgecolor)


def legend_handles(colors, labels=None, *, lw=1.5):
    """Line2D legend handles, one per color; `labels` optionally bakes legend text in."""
    if labels is None:
        return [Line2D([0], [0], color=c, lw=lw) for c in colors]
    return [Line2D([0], [0], color=c, lw=lw, label=l) for c, l in zip(colors, labels)]


def set_mpl():
    mpl.rcParams['font.size'] = 8
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42
    mpl.rcParams['savefig.dpi'] = 600
    mpl.rcParams['axes.spines.right'] = False
    mpl.rcParams['axes.spines.top'] = False


def plot_neural_classifier_accuracies(layers, train_accuracies, test_accuracies, axis_name, hidden_method, save_dir, size=3):
    """Plot train and test accuracies for each layer's classifier."""
    plt.figure(figsize=(size, size))
    plt.plot(layers, train_accuracies, label="Train")
    plt.plot(layers, test_accuracies, label="Test")
    plt.axhline(y=0.5, color='r', linestyle='--', label="Chance level")
    plt.xlabel("Layer")
    plt.ylabel(f"{axis_name} Accuracy")
    plt.title(hidden_method)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"hidden_axis_accuracies_{axis_name}.pdf", **PLOT_PARAMS)
    plt.close()


def plot_neuro_scores_distribution(layers, scores, save_file):
    plt.figure(figsize=(12, 12))
    n_layers = len(layers)
    n_row = int(n_layers ** 0.5) + 1
    for layer in layers:
        plt.subplot(n_row, n_row, layer + 1)
        score = scores[layer]
        plt.hist(score, bins=20)
        plt.title(layer)
    plt.tight_layout()
    plt.savefig(f'{save_file}.png', **PLOT_PARAMS)
    plt.close()
