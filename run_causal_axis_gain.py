"""Run causal axis-gain neurofeedback experiments from configs/causal_gain.yml.

Centered variance gain on a PC axis: h' = h + (alpha - 1) * (h·u - mean_t(h·u)) * u
keeps the mean projection along u unchanged and scales the variance by alpha^2.
Intervenes at each target_layer in the same representation space the PC axis was
trained on: pre-norm decoder output for non-last layers, post-norm `model.norm`
output for the last layer (matching the prep-time hidden states).

Auto-runs `main_prep.run_prep` if classifier / example-score pkls are missing.
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from joblib import load

from analysis.classifiers import load_clf_dispatch
from analysis.geometry import compute_icl_geometry_csvs
from analysis.plot_pred import get_metrics
from configs.settings import PROJECT_ROOT, get_experiment_dir, get_layer_indices, get_prep_dir
from main_prep import run_prep
from neurofeedback import build_save_indices, run_axis_experiment
from utils import load_exp_cfg, load_lm, load_yaml

PROJECTION_STATS_COLUMNS = ('before_mean', 'before_var', 'after_mean', 'after_var')


def resolve_layers(spec, num_hidden_layers: int) -> list[int]:
    """int n -> n evenly spaced layers; list -> map 'first'/'middle'/'last' and pass ints through."""
    if isinstance(spec, int):
        return get_layer_indices(num_hidden_layers, spec)
    lookup = {"first": 0, "middle": num_hidden_layers // 2, "last": num_hidden_layers - 1}
    return [lookup[n] if isinstance(n, str) else int(n) for n in spec]


def _axis_to_tensor(axis, device, dtype):
    if isinstance(axis, torch.Tensor):
        axis = axis.detach()
    else:
        axis = torch.as_tensor(axis)
    axis = axis.to(device=device, dtype=torch.float32)
    return (axis / axis.norm()).to(dtype=dtype)


def make_axis_gain_intervention_builder(axis_per_layer, alpha):
    """Build intervention_builder for predict_score_by_examples.

    axis_per_layer: dict[target_layer -> axis vector] (any tensor or array).
    Returns a builder(target_layer, score_positions) -> (interventions, get_extras),
    where the intervention applies a centered variance gain at score_positions
    along the per-layer axis, and get_extras() returns {'projection_stats': ...}.
    """
    def builder(target_layer, positions):
        axis = axis_per_layer[target_layer]
        stats_holder = {}

        def cb(hidden):  # hidden: (1, seq_len, hidden_size)
            u = _axis_to_tensor(axis, hidden.device, hidden.dtype)
            u_f32 = u.float()
            h = hidden[:, positions, :].float()                       # (1, n_positions, d)
            proj = h @ u_f32                                           # (1, n_positions)
            mean_t = proj.mean(dim=1, keepdim=True)
            delta = ((alpha - 1.0) * (proj - mean_t)[..., None] * u_f32)  # (1, n_positions, d)

            new_hidden = hidden.clone()
            new_hidden[:, positions, :] = new_hidden[:, positions, :] + delta.to(hidden.dtype)

            after_proj = new_hidden[:, positions, :].float() @ u_f32
            stats_holder['stats'] = (
                proj.mean().item(), proj.var(unbiased=False).item(),
                after_proj.mean().item(), after_proj.var(unbiased=False).item(),
            )
            return new_hidden

        def get_extras():
            return {'projection_stats': np.array(stats_holder['stats'], dtype=np.float32)}

        return {target_layer: cb}, get_extras

    return builder


def ensure_prep_artifacts(prep_dir, method, pc_numbers, model, tokenizer, cfg, dataset):
    """Run prep automatically if classifier / example-score pkls are missing."""
    required = [prep_dir / f"hidden_{method}_classifiers_pcascore_pc1.pkl"]
    required += [prep_dir / f"hidden_{method}_pcascore_pc{pc}_example_scores.pkl" for pc in pc_numbers]
    missing = [p for p in required if not p.exists()]
    if missing:
        print(f"Missing prep artifacts in {prep_dir}:\n  " + "\n  ".join(str(p) for p in missing))
        print("Running prep...")
        run_prep(model, tokenizer, cfg, dataset)


def _validate_or_init_metadata(metadata_path, current):
    """If metadata.npz exists, verify it matches `current`; else write `current` upfront.

    Writing first lets a crashed run resume into the same dir (per-axis skip logic
    re-uses existing .bin/.npz), while config drift on the same alpha is caught early
    instead of producing shape-mismatched bin / metadata pairs.
    """
    if metadata_path.exists():
        existing = np.load(metadata_path, allow_pickle=False)
        for key, val in current.items():
            if key not in existing or not np.array_equal(existing[key], val):
                raise RuntimeError(
                    f"Existing causal results at {metadata_path.parent} disagree on '{key}' "
                    f"(found {existing[key] if key in existing else 'missing'} vs current {val}).\n"
                    f"Delete the directory to start fresh or pick a different alpha."
                )
        return
    np.savez_compressed(metadata_path, **current)


def run_causal_axis_gain(model, tokenizer, cfg, causal_cfg):
    dataset = causal_cfg["dataset"]
    pc_numbers = causal_cfg["axis_gain"]["axes"]
    prep_dir = get_prep_dir(cfg.model_name, dataset)
    ensure_prep_artifacts(prep_dir, cfg.process_hidden_method, pc_numbers, model, tokenizer, cfg, dataset)

    pc_classifiers = load_clf_dispatch(prep_dir / f"hidden_{cfg.process_hidden_method}_classifiers_pcascore_pc1.pkl")
    target_layers = resolve_layers(causal_cfg["axis_gain"]["target_layers"], model.config.num_hidden_layers)
    record_layers = resolve_layers(causal_cfg["axis_gain"]["record_layers"], model.config.num_hidden_layers)
    save_indices = build_save_indices(cfg.n_icl_examples_report)

    exp_start = int(causal_cfg["exp_start"])
    exp_end = int(causal_cfg["exp_end"])
    hiddens_shape = (
        exp_end - exp_start, 2, len(target_layers),
        len(save_indices), len(record_layers), model.config.hidden_size,
    )
    extra_arrays = {'projection_stats': {'shape_tail': (len(PROJECTION_STATS_COLUMNS),), 'dtype': np.float32}}
    extra_save_kwargs = {'projection_stats_columns': np.array(PROJECTION_STATS_COLUMNS)}

    # alpha may be a single value or a list of gains to sweep; each gets its own save_dir.
    alpha_spec = causal_cfg["axis_gain"]["alpha"]
    alphas = alpha_spec if isinstance(alpha_spec, (list, tuple)) else [alpha_spec]
    for alpha in (float(a) for a in alphas):
        save_dir = get_experiment_dir(cfg.model_name, cfg.model_name, dataset) / f"causal_axis_gain_alpha{alpha:g}"
        # prediction_results.pkl is written only after run_baseline_analysis finishes,
        # so its presence means this alpha fully completed — skip the whole run.
        if (save_dir / "prediction_results.pkl").exists():
            print(f"Skipping alpha={alpha:g}: already complete at {save_dir}")
            continue
        os.makedirs(save_dir, exist_ok=True)

        metadata = {
            'save_indices': np.array(save_indices),
            'target_layers': np.array(target_layers),
            'record_layers': np.array(record_layers),
            'hiddens_shape': np.array(hiddens_shape),
            'hiddens_dtype': np.array(str(model.dtype)),
            'axis_gain_alpha': np.array(alpha),
            'axis_gain_pcs': np.array(pc_numbers),
        }
        _validate_or_init_metadata(save_dir / "metadata.npz", metadata)

        for pc_number in pc_numbers:
            examples_scores = load(prep_dir / f"hidden_{cfg.process_hidden_method}_pcascore_pc{pc_number}_example_scores.pkl")
            # Pull each PC axis directly from components_ — avoids mutating clf.pc_number.
            axis_per_layer = {layer: pc_classifiers[layer].components_[pc_number - 1] for layer in target_layers}
            builder = make_axis_gain_intervention_builder(axis_per_layer, alpha)

            axis_name = f"pcascore_pc{pc_number}"
            done = run_axis_experiment(
                model, tokenizer, examples_scores, axis_name, cfg.process_hidden_method,
                target_layers, record_layers, save_indices, save_dir,
                exp_start, exp_end, cfg,
                intervention_builder=builder,
                extra_arrays=extra_arrays,
                extra_save_kwargs=extra_save_kwargs,
            )
            print(f"{'Completed' if done else 'Skipping'} causal axis: {axis_name}")

        print(f"Saved causal axis-gain results to {save_dir}")
        run_baseline_analysis(save_dir, pc_numbers,
                              n_exp=exp_end - exp_start, n_sample=cfg.n_icl_examples_report,
                              model_name=cfg.model_name, dataset=dataset, alpha=alpha)


def _prediction_metric_row(metrics_data, pc, target_layer):
    pc_idx = list(metrics_data['pcs']).index(pc)
    target_idx = list(metrics_data['target_layers']).index(target_layer)
    acc = metrics_data['acc'][pc_idx, target_idx]
    return {
        'acc_all': acc.mean(),
        'acc_first50': acc[:, :50].mean(),
        'acc_last50': acc[:, -50:].mean(),
        'acc_last100': acc[:, -100:].mean(),
        'learning_gain': acc[:, -50:].mean() - acc[:, :50].mean(),
        'ce': metrics_data['ce_loss'][pc_idx, target_idx].mean(),
        'entropy': metrics_data['entropy'][pc_idx, target_idx].mean(),
    }


def _projection_stats_row(save_dir, pc, target_layer):
    metadata = np.load(save_dir / "metadata.npz", allow_pickle=False)
    target_idx = list(metadata['target_layers']).index(target_layer)
    scores = np.load(save_dir / f"scores_pcascore_pc{pc}.npz", allow_pickle=False)
    stats = scores['projection_stats'][:, :, target_idx]  # [n_exp, flip, stat]
    cols = [str(c) for c in scores['projection_stats_columns']]
    before_mean = stats[..., cols.index('before_mean')]
    before_var = stats[..., cols.index('before_var')]
    after_mean = stats[..., cols.index('after_mean')]
    after_var = stats[..., cols.index('after_var')]
    return {
        'var_before': before_var.mean(),
        'var_after': after_var.mean(),
        'var_ratio': after_var.mean() / before_var.mean(),
        'mean_shift_abs': np.abs(after_mean - before_mean).mean(),
    }


def write_causal_axis_gain_prediction_summaries(save_dir, pc_numbers, model_name, dataset, alpha):
    """Write compact original-vs-causal ICL accuracy summaries for this model run."""
    baseline = load(save_dir.parent / "prediction_results.pkl")
    causal = load(save_dir / "prediction_results.pkl")
    target_layers = [int(layer) for layer in causal['target_layers']]

    records = []
    target_layer_quantiles = {
        layer: i / (len(target_layers) - 1) if len(target_layers) > 1 else 0.0
        for i, layer in enumerate(target_layers)
    }
    for pc in pc_numbers:
        for target_layer in target_layers:
            row = {
                'model': model_name,
                'dataset': dataset,
                'alpha': alpha,
                'pc': int(pc),
                'axis': f'PC{pc}',
                'target_layer': target_layer,
                'target_layer_quantile': target_layer_quantiles[target_layer],
            }
            baseline_metrics = _prediction_metric_row(baseline, pc, target_layer)
            causal_metrics = _prediction_metric_row(causal, pc, target_layer)
            for metric, value in baseline_metrics.items():
                row[f'{metric}_baseline'] = value
                row[f'{metric}_causal'] = causal_metrics[metric]
                row[f'{metric}_delta'] = causal_metrics[metric] - value
            row.update(_projection_stats_row(save_dir, pc, target_layer))
            records.append(row)

    cell_df = pd.DataFrame.from_records(records)
    cell_df.to_csv(save_dir / "causal_axis_gain_target_layer_axis_summary.csv", index=False)

    numeric_cols = cell_df.select_dtypes(include=np.number).columns.difference(
        ['alpha', 'pc', 'target_layer', 'target_layer_quantile'])
    by_target_layer = cell_df.groupby(
        ['model', 'dataset', 'alpha', 'target_layer_quantile', 'target_layer'], as_index=False
    )[numeric_cols].mean()
    by_target_layer.to_csv(save_dir / "causal_axis_gain_by_target_layer.csv", index=False)

    by_axis = cell_df.groupby(
        ['model', 'dataset', 'alpha', 'pc', 'axis'], as_index=False
    )[numeric_cols].mean()
    by_axis.to_csv(save_dir / "causal_axis_gain_by_axis.csv", index=False)
    print(f"Saved causal axis-gain ICL summaries to {save_dir}")


def run_baseline_analysis(save_dir, pc_numbers, n_exp, n_sample, model_name, dataset, alpha):
    """Data-only pred + geometry analysis on causal results — saves pkl/CSVs, no plots.

    Restricted to the intervened PC axes (no LR). For baseline comparison against the
    matching axes in the un-intervened run, not for standalone plotting.
    """
    axes_file = [f'pcascore_pc{pc}' for pc in pc_numbers]

    get_metrics(pc_numbers, save_dir, n_exp=n_exp, n_sample=n_sample)
    compute_icl_geometry_csvs(save_dir, axes_file)
    write_causal_axis_gain_prediction_summaries(save_dir, pc_numbers, model_name, dataset, alpha)
    print(f"Saved baseline analysis (pred + geometry CSVs) to {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run causal axis-gain neurofeedback experiments")
    parser.add_argument("--config", default="configs/causal_gain.yml")
    parser.add_argument("--model", default=None, help="Override the model alias or HF path in the causal config")
    args = parser.parse_args()

    causal_cfg = load_yaml(PROJECT_ROOT / args.config)
    if args.model is not None:
        causal_cfg["model"] = args.model
    cfg = load_exp_cfg(causal_cfg["model"])
    model, tokenizer = load_lm(cfg.model_name)
    run_causal_axis_gain(model, tokenizer, cfg, causal_cfg)
