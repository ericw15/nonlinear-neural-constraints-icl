from joblib import load
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.spatial.distance import cosine
from analysis.classifiers import load_clf_dispatch
from analysis.process_hidden import eval_classify_hiddens
from configs.settings import get_prep_dir
from pathlib import Path
from analysis.plotter import PLOT_PARAMS, set_mpl


def explained_variance_on_direction(X: np.ndarray, w: np.ndarray):
    X_centered = X - X.mean(axis=0)
    projection = X_centered @ w
    return np.var(projection)


def calc_explained_variance(train_X):
    explained_variances = []
    for layer, X in train_X.items():
        X = X - X.mean(axis=0)
        pca = PCA(n_components=np.min(X.shape)-1)
        pca.fit(X)
        explained_variance = pca.explained_variance_ratio_
        explained_variances.append(explained_variance)
    explained_variances = np.array(explained_variances) # shape: [n_layers, n_components]
    explained_variance_mean = np.mean(explained_variances, axis=0)
    return explained_variance_mean


def plot_explained_variance(explained_variance_mean, lr_explained_variance_mean, pcs, colors, save_dir, fig_format='svg'):
    diff = np.abs(explained_variance_mean - lr_explained_variance_mean)
    min_idx = np.argmin(diff)
    x_cross = min_idx + 1
    y_cross = explained_variance_mean[min_idx]

    plt.figure(figsize=(2, 1.75), dpi=300)
    plt.loglog(range(1, len(explained_variance_mean) + 1), explained_variance_mean, color='grey')
    for pc_number, color in zip(pcs,colors):
        plt.plot([pc_number, pc_number], [explained_variance_mean[-1], explained_variance_mean[pc_number-1]], '--',
                 label=f'PC {pc_number}',color=color, linewidth=1.5)
    plt.plot([x_cross], [y_cross], 'x', color='red', label='LR', markersize=6)
    plt.xlim(0.9, len(explained_variance_mean))
    plt.ylim(1e-4, 0.1)
    plt.xlabel('Principal Component')
    plt.ylabel('Variance Explained')
    plt.tight_layout()
    plt.savefig(save_dir / f"axis_property/hidden_explained_variance.{fig_format}", **PLOT_PARAMS)
    plt.show()
    plt.close()


def plot_lr_pc_axis_similarity(lr_pca_similarity, lr_clf, pcs, colors, save_dir, fig_format='svg'):
    plt.figure(figsize=(2, 1.75), dpi=300)
    for i, pc in enumerate(pcs):
        plt.plot(range(len(lr_clf)), np.abs(lr_pca_similarity[:, i]), label=f'PC{pc}',
                 color=colors[i], linewidth=1, alpha=0.7)
    plt.legend(fontsize=5, loc='upper right', bbox_to_anchor=(1.05, 1.1))
    plt.xticks([0, 15, 31], ['1', '16', '32'])
    plt.xlabel('Layer')
    plt.ylabel('Similarity: LR axis vs. PCs', fontsize=7)
    plt.tight_layout()
    plt.savefig(save_dir / f"axis_property/lr_pca_similarity.{fig_format}", **PLOT_PARAMS)
    plt.close()


def plot_layers_pc_lr_classifier_performance(data_dict, lr_clf, pca_clf, pcs, save_dir, fig_format='svg'):
    train_X, train_y = data_dict["train"]["X"], data_dict["train"]["y"]
    test_X, test_y = data_dict["test"]["X"], data_dict["test"]["y"]

    n_cols = 4
    fig, ax = plt.subplots(2, n_cols, figsize=(6, 3), dpi=300, sharey=True, sharex=True)
    for i, pc_number in enumerate(pcs):
        all_train_accuracies = eval_classify_hiddens(train_X, pca_clf, return_type='accuracy', labels=train_y, pc_number=pc_number)
        all_test_accuracies = eval_classify_hiddens(test_X, pca_clf, return_type='accuracy', labels=test_y, pc_number=pc_number)
        ax[i // n_cols, i % n_cols].plot(list(all_train_accuracies.keys()), list(all_train_accuracies.values()), label="Train")
        ax[i // n_cols, i % n_cols].plot(list(all_test_accuracies.keys()), list(all_test_accuracies.values()), label="Test")
        ax[i // n_cols, i % n_cols].axhline(y=0.5, color='grey', linestyle='--')  # chance level
        ax[i // n_cols, i % n_cols].set_xlabel("Layer")
        ax[i // n_cols, i % n_cols].set_title(f"PC{pc_number}")

    all_train_accuracies = eval_classify_hiddens(train_X, lr_clf, return_type='accuracy', labels=train_y)
    all_test_accuracies = eval_classify_hiddens(test_X, lr_clf, return_type='accuracy', labels=test_y)
    ax[-1, -1].plot(list(all_train_accuracies.keys()), list(all_train_accuracies.values()), label="Train")
    ax[-1, -1].plot(list(all_test_accuracies.keys()), list(all_test_accuracies.values()), label="Test")
    ax[-1, -1].axhline(y=0.5, color='grey', linestyle='--')  # chance level
    ax[-1, -1].set_xlabel("Layer")
    ax[-1, -1].set_title("LR")

    for i in range(2):
        ax[i, 0].set_ylabel("Accuracy")
    ax[0, 0].legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"axis_property/classifier_performance.{fig_format}", **PLOT_PARAMS)
    plt.close()


if __name__ == "__main__":
    fig_format = 'svg'
    set_mpl()
    cmap = plt.get_cmap('viridis')
    pcs = [1, 2, 4, 8, 32, 128, 512]
    pc_positions = np.linspace(1, 0, len(pcs))
    colors = [cmap(p) for p in pc_positions]

    model_name = "meta-llama/Llama-3.1-8B-Instruct"
    dataset_name = "commonsense"
    method = "mean"
    save_dir = get_prep_dir(model_name, dataset_name)

    (save_dir / "axis_property").mkdir(parents=True, exist_ok=True)

    data_dict = load(save_dir / f"hidden_{method}_data_Xy.pkl")
    train_X, train_y = data_dict["train"]["X"], data_dict["train"]["y"]
    test_X, test_y = data_dict["test"]["X"], data_dict["test"]["y"]
    lr_clf = load_clf_dispatch(save_dir / f"hidden_{method}_classifiers_lr.pkl")
    pca_clf = load_clf_dispatch(save_dir / f"hidden_{method}_classifiers_pcascore_pc1.pkl")

    # Uncomment to run explained variance and similarity analysis
    # explained_variance_mean = calc_explained_variance(train_X)
    # lr_explained_variance = []
    # lr_pca_similarity = np.zeros((len(lr_clf), len(pcs))) # shape: [n_layers, n_components]
    #
    # for layer, clf in lr_clf.items():
    #     X = train_X[layer]
    #     w = clf.coef_.squeeze()
    #     w /= np.linalg.norm(w)
    #     explained_variance = explained_variance_on_direction(X, w)
    #     total_variance = np.var(X, axis=0).sum()
    #     lr_explained_variance.append(explained_variance / total_variance)
    #
    #     for i, pc in enumerate(pcs):
    #         layer_pca_clf = pca_clf[layer]
    #         layer_pca_clf.pc_number = pc
    #         lr_pca_similarity[layer, i] = 1 - cosine(w, layer_pca_clf.axis_)
    #
    # lr_explained_variance = np.array(lr_explained_variance) # shape: [n_layers, n_components]
    # lr_explained_variance_mean = np.mean(lr_explained_variance, axis=0)
    #
    # plot_explained_variance(explained_variance_mean, lr_explained_variance_mean, pcs, colors, save_dir, fig_format)
    # plot_lr_pc_axis_similarity(lr_pca_similarity, lr_clf, pcs, colors, save_dir, fig_format)
    # plot_layers_pc_lr_classifier_performance(data_dict, lr_clf, pca_clf, pcs, save_dir, fig_format)
