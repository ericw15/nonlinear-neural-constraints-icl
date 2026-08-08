"""Compute optimal classifier performance from saved hidden states."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import pandas as pd
from tqdm import trange
from joblib import load
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from analysis.classifiers import load_clf_dispatch

from analysis.process_hidden import eval_classify_hiddens
from analysis.stats_fn import mean_ci
from configs.settings import get_axis_display_names, axis_display_name, get_prep_dir, RESULTS_ROOT
from analysis.plotter import PLOT_PARAMS, set_mpl
from utils import load_exp_cfg, binarize, safe_dump

ANALYSIS_MODELS = [
    "llama3.1_8b", "llama3.2_3b", "llama3.2_1b",
    "qwen2.5_7b", "qwen2.5_3b", "qwen2.5_1.5b"
]

def make_lr():
    return GridSearchCV(
        LogisticRegression(solver='lbfgs', max_iter=2000, class_weight='balanced'),
        param_grid={'C': [0.01, 0.1, 1.0]}, cv=4, scoring='accuracy')


def _get_model_colors():
    """Generate color mapping for analysis models using red/blue colormaps."""
    model_size = 3
    red_cmap = plt.get_cmap('Reds_r')
    blue_cmap = plt.get_cmap('Blues_r')
    reds = [red_cmap(i / model_size) for i in range(model_size)]
    blues = [blue_cmap(i / model_size) for i in range(model_size)]
    return {
        'llama3.1_8b': reds[0], 'llama3.2_3b': reds[1], 'llama3.2_1b': reds[2],
        'qwen2.5_7b': blues[0], 'qwen2.5_3b': blues[1], 'qwen2.5_1.5b': blues[2]
    }


def build_labels(cfg, train_x, train_y, test_x, test_y, save_dir: Path):
    """For lr, use sentence labels as targets. For pca, use pca scores (project hiddens to axis) as targets."""
    n_layers = train_x.shape[0]
    if cfg.clf == "lr":
        return {layer: (np.asarray(train_y), np.asarray(test_y)) for layer in range(n_layers)}

    clf_name = "pcascore_pc1" if cfg.clf == "pcascore" else cfg.clf
    all_classifiers = load_clf_dispatch(save_dir / f"hidden_{cfg.process_hidden_method}_classifiers_{clf_name}.pkl")
    train_scores = eval_classify_hiddens(train_x, all_classifiers, return_type="score", pc_number=cfg.pc_number)
    test_scores = eval_classify_hiddens(test_x, all_classifiers, return_type="score", pc_number=cfg.pc_number)

    labels_by_layer = {}
    for layer in range(n_layers):
        labels_by_layer[layer] = (binarize(train_scores[layer]), binarize(test_scores[layer]))
    return labels_by_layer


def get_nf_optimal_perf(train_x, test_x, labels_by_layer, fitted_clfs=None, use_scaler=False):
    """Train per-layer LR on a subset and return test accuracy, CE loss, and fitted classifiers.

    Args:
        train_x: (n_layers, n_train, d) training hidden states
        test_x: (n_layers, n_test, d) test hidden states
        labels_by_layer: dict mapping layer -> (train_labels, test_labels)
        fitted_clfs: optional dict of pre-fitted classifiers per layer; if provided, skip fitting
        use_scaler: whether to apply StandardScaler to hidden states before training

    Returns:
        all_acc: (n_layers,) test accuracy per layer
        all_ce: (n_layers,) cross-entropy loss per layer
        all_clfs: dict of fitted classifiers per layer
    """
    n_layers = train_x.shape[0]
    all_acc = np.full(n_layers, np.nan)
    all_ce = np.full(n_layers, np.nan)
    all_clfs = {} if fitted_clfs is None else fitted_clfs

    for layer in trange(n_layers):
        train_labels, test_labels = labels_by_layer[layer]

        if fitted_clfs is None:
            clf = make_lr()

            if use_scaler:
                scaler = StandardScaler()
                scaler.fit(train_x[layer])
                train_x_layer = scaler.transform(train_x[layer])
                test_x_layer = scaler.transform(test_x[layer])
            else:
                train_x_layer = train_x[layer]
                test_x_layer = test_x[layer]

            clf.fit(train_x_layer, train_labels)
            all_clfs[layer] = clf
        else:
            clf = fitted_clfs[layer]
            test_x_layer = test_x[layer]

        all_acc[layer] = clf.score(test_x_layer, test_labels)
        probs = clf.predict_proba(test_x_layer)
        all_ce[layer] = log_loss(test_labels, probs, labels=clf.classes_, normalize=True)

    return all_acc, all_ce, all_clfs


def plot_optimal_test_accuracy(plot_df, colors, save_dir: Path, chance=0.5):
    """Plot test accuracy vs layer; one line per clf/pc."""
    plt.figure(figsize=(4, 3))
    for i, pc_number in enumerate(plot_df["pc_number"].unique()):
        subset = plot_df[plot_df["pc_number"] == pc_number].sort_values("layer")
        label = axis_display_name(pc_number)
        color = 'red' if pc_number == -1 else colors[i-1]
        plt.plot(subset["layer"]+1, subset["acc"], color=color, alpha=0.7, label=label)
    plt.axhline(y=chance, color="r", linestyle="--", label="Chance")
    plt.xlabel("Layer")
    plt.ylabel("Test Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "optimal_test_perf.pdf", **PLOT_PARAMS)
    plt.close()


def plot_models_optimal_perf(dataset_name, pcs):
    """Plot optimal performance across models, one line per model."""
    colors = _get_model_colors()

    plt.figure(figsize=(2.5, 2), dpi=300)
    for model in ANALYSIS_MODELS:
        cfg = load_exp_cfg(model)
        layers_acc = load(get_prep_dir(cfg.model_name, dataset_name) / 'axis_property' / 'layers_acc_ideal_observer.pkl')
        acc_mean = []
        acc_ci = []
        mean, ci = mean_ci(np.array(layers_acc['lr']), axis=0)
        acc_mean.append(mean)
        acc_ci.append(ci)
        for pc in pcs:
            mean, ci = mean_ci(np.array(layers_acc[pc]), axis=0)
            acc_mean.append(mean)
            acc_ci.append(ci)

        acc_mean = np.array(acc_mean)
        acc_ci = np.array(acc_ci)
        plt.plot(acc_mean, color=colors[model], alpha=0.7, label=model)
    plt.ylim(0.5, 1)
    plt.legend(fontsize=6)
    plt.xlabel("Target Axis")
    plt.xticks(range(len(pcs) + 1), get_axis_display_names(pcs), fontsize=5.5)
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(RESULTS_ROOT / 'ideal_perf_layers_models.svg', **PLOT_PARAMS)
    plt.close()


def evaluate_optimal_perf(cfg, save_dir: Path, fitted_clfs=None, use_scaler=False):
    data_dict = load(save_dir / f"hidden_{cfg.process_hidden_method}_data_Xy.pkl")
    train, test = data_dict["train"], data_dict["test"]
    labels_by_layer = build_labels(cfg, train["X"], train["y"], test["X"], test["y"], save_dir)
    acc, loss, all_clfs = get_nf_optimal_perf(train["X"], test["X"], labels_by_layer, fitted_clfs, use_scaler)

    records = []
    if cfg.clf == "lr":
        pc_number = -1  # no pc number for lr
    else:
        pc_number = cfg.pc_number

    for layer in range(acc.shape[0]):
        records.append({"clf": cfg.clf, "pc_number": pc_number, "layer": layer, "acc": acc[layer], "loss": loss[layer]})

    return pd.DataFrame.from_records(records), all_clfs


if __name__ == "__main__":
    model_name = "llama3_8b"
    set_mpl()
    cfg_base = load_exp_cfg(model_name)
    dataset_name = "commonsense"
    use_scaler = False
    save_dir = RESULTS_ROOT / cfg_base.model_name.replace("/", "_") / dataset_name

    cfgs = [load_exp_cfg(model_name, clf="lr")]
    cfgs.extend(load_exp_cfg(model_name, pc_number=pc, clf="pcascore") for pc in cfg_base.all_pc_exp)
    all_results = []
    all_clfs = {}
    for cfg in cfgs:
        df, clfs = evaluate_optimal_perf(cfg, save_dir, use_scaler=use_scaler)
        all_results.append(df)
        all_clfs[(cfg.clf, cfg.pc_number)] = clfs

    results_df = pd.concat(all_results, ignore_index=True)
    suffix = "_scaler" if use_scaler else ""
    output_file = save_dir / f"optimal_perf_hidden_{cfg_base.process_hidden_method}{suffix}"
    results_df.to_csv(output_file.with_suffix(".csv"), index=False)
    safe_dump(all_clfs, output_file.with_suffix(".pkl"))

    cmap = plt.get_cmap('viridis')
    pcs = np.linspace(1, 0, len(cfg_base.all_pc_exp))
    colors = [cmap(p) for p in pcs]
    plot_optimal_test_accuracy(results_df, colors, save_dir)
