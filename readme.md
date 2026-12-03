# Nonlinear Neural Constraints of In-Context Learning

Unofficial fork for [Large language models reorganize representational geometry during in-context learning](https://arxiv.org/abs/2605.28854)..

## Architecture

```text
data/load.py -> main_prep.py -> results/<model>/<dataset>/
                    |                     |
                    v                     v
          hidden states + classifiers     |
                                          v
                                 neurofeedback.py
                                          |
                                          v
                            analysis/ -> figures + CSVs
```

1. **Prep** (`main_prep.py`): extract hidden states, train per-layer LR and PCA classifiers, and generate baseline neurofeedback scores.
2. **Prediction** (`neurofeedback.py`): use LR and PCA axes to test whether an LLM can infer its neurofeedback labels through ICL. Results are saved as torch bf16 memmaps (`.bin`) and NumPy archives (`.npz`). Scores are **shown labels**: ground truth when `flip=0`, inverted when `flip=1`.
3. **Analysis** (`analysis/`): measure optimal neural prediction, representation geometry, cognitive-model fits, ICL prediction behavior, and aggregate statistics.

## Quick Start

Requirements: Python 3.10–3.13, `uv`, and a CUDA-capable GPU. Gated Hugging Face models also require model access and authentication.

Install the PyTorch build matching your CUDA runtime (`cu124`, `cu128`, or `cu130`):

```bash
uv sync --extra cu128
```

Run the stages separately:

```bash
# Prepare hidden states and classifiers
uv run python main_prep.py --model gemma3_4b --dataset commonsense

# Run the prediction experiment
uv run python neurofeedback.py --model gemma3_4b --dataset commonsense

# Plot prediction results
uv run python -m analysis.plot_pred --model gemma3_4b --dataset commonsense
```

Or run the full pipeline for one model and dataset:

```bash
uv run python run_all.py --model gemma3_4b --dataset commonsense
```

For cross-model experiments, pass `--model_s` (subject model providing scores) and `--model_e` (experimenter model making predictions) to `neurofeedback.py`.

## Sharded runs on Slurm

`neurofeedback.py` takes `--axes` (run a subset of axes) and `--out_subdir` (write into a subdirectory of the experiment directory), so one run can be split across many jobs by axis and experiment range. `merge_shards.py` stitches the shards back into the normal single-run layout (it checks that every experiment is covered exactly once before writing). Experiments are seeded by their index, so shards reproduce a serial run.

```bash
# Prep must already be done. Submits a GPU job array (axes x shards) plus a dependent CPU merge job.
slurm/submit_sharded.sh --model gemma3_4b --dataset commonsense --n_exp 100 --n_shards 4   # 8 axes x 4 = 32 jobs
slurm/submit_sharded.sh --model gemma3_4b --dry_run                                        # show the plan only
```

Defaults: `--max_jobs 32` caps the number of GPU jobs, logs go to `~/nf_logs/`, and the merge job refuses to overwrite existing results in the experiment directory. After a successful merge, `<experiment dir>/shards/` can be deleted.

## Directory Structure

| Path | Purpose |
| --- | --- |
| `analysis/` | Analysis scripts and shared modules. See [`analysis/README.md`](analysis/README.md). |
| `configs/` | Experiment settings and prompt templates. See [`configs/README.md`](configs/README.md). |
| `data/` | Dataset loader and local data. |
| `results/` | Hidden states, classifiers, experiment outputs, and figures. Configurable with `DATA_DIR`. |

## Result Artifacts

Outputs default to `results/`. If `DATA_DIR` is set, they go to `$DATA_DIR/Neurofeedback-ICL/results/`.

### Prep: `results/<model>/<dataset>/`

`{method}` is the hidden-state extraction method, such as `mean`.

| File | Contents |
| --- | --- |
| `hidden_{method}_data_Xy.pkl` | Train/test hidden states and labels. `X`: `(n_layers, n_samples, hidden_size)`; `y`: `(n_samples,)`. |
| `hidden_{method}_classifiers_lr.pkl` | Per-layer LR classifiers. |
| `hidden_{method}_classifiers_pcascore_pc1.pkl` | Per-layer PCA classifiers shared across PC numbers. |
| `hidden_{method}_lr_example_scores.pkl` | Per-layer LR scores for ICL examples, plus a `sentences` column. |
| `hidden_{method}_pcascore_pc{N}_example_scores.pkl` | PCA scores for PC 1, 2, 4, 8, 32, 128, or 512. |

### Prediction: `results/<model_s>-<model_e>/<dataset>/`

| File | Format / Shape | Contents |
| --- | --- | --- |
| `scores_{axis}.npz` | NumPy archive | `all_example_est_probs` `(n_exp, 2, n_layers, n_examples, 2)`, `label_scores` `(n_exp, 2, n_layers, n_examples)`, `original_scores`, and `exp_idx`. Flip dimension: 0 = ground truth, 1 = inverted. |
| `hiddens_{axis}.bin` | torch bf16 memmap | Hidden states at recorded layers; shape is stored in metadata. |
| `metadata.npz` | NumPy archive | `record_layers`, `target_layers`, `save_indices`, `hiddens_shape`, and `hiddens_dtype`. |
| `prediction_results.pkl` | joblib cache | Derived `acc`, `ce_loss`, and `entropy`, each shaped `(n_axes, n_layers, n_exp, n_samples)`, plus `pcs` and `target_layers`. Created on the first `plot_pred.get_metrics()` call and reused thereafter. |

### Analysis Outputs

| Path | Contents |
| --- | --- |
| `results/<model_s>-<model_e>/<dataset>/prediction/` | Prediction accuracy, loss, entropy, and per-layer plots from `analysis/plot_pred.py`. |
| `results/<model_s>-<model_e>/<dataset>/geometry/` | Per-axis and per-layer `geometry_per_icl_example_{axis}_target{layer}.csv` files with capacity, radius, dimension, and SNR. |
| `results/summary/` | Geometry and prediction summaries across models or datasets from `analysis/summary.py`. |

## Configuration

| Setting | Default | Effect |
| --- | --- | --- |
| `DATA_DIR` | unset | Store results under `$DATA_DIR/Neurofeedback-ICL/results/`; otherwise use repository-local `results/`. |
| `NF_ICL_MODEL_CACHE` | unset | Cache models under `$NF_ICL_MODEL_CACHE/downloaded_models/`; overrides `cache_dir`. |
| `cache_dir` | `null` | Optional model-cache root in `configs/nf_exp1.yml`. |

See [`configs/nf_exp1.yml`](configs/nf_exp1.yml) for experiment settings and [`configs/README.md`](configs/README.md) for the full schema and prompt placeholders.

## Scripts

| File | Purpose |
| --- | --- |
| `run_all.py` | Run prep, prediction, and analysis for one model and dataset. |
| `main_prep.py` | Extract hidden states, train classifiers, and generate baseline scores. |
| `neurofeedback.py` | Run LR and PCA neurofeedback prediction experiments. |
| `analysis/plot_pred.py` | Plot accuracy, loss, and entropy against the number of ICL examples. |
| `analysis/plotter.py` | Shared plotting utilities and Matplotlib defaults. |
| `utils.py` | Config/model loading, binarization, tag finding, serialization, and memmap access. |

## Supported Models

Common CLI aliases are listed below. The complete registry is in [`configs/settings.py`](configs/settings.py).

| Alias | Model |
| --- | --- |
| `llama3_1b`, `llama3.2_1b` | `meta-llama/Llama-3.2-1B-Instruct` |
| `llama3_3b`, `llama3.2_3b` | `meta-llama/Llama-3.2-3B-Instruct` |
| `llama3_8b`, `llama3.1_8b` | `meta-llama/Llama-3.1-8B-Instruct` |
| `llama3_70b`, `llama3.1_70b` | `meta-llama/Llama-3.1-70B-Instruct` |
| `qwen3_4b` | `Qwen/Qwen3-4B-Instruct-2507` |
| `gemma3_1b` | `google/gemma-3-1b-it` |
| `gemma3_4b` | `OpenPipe/gemma-3-4b-it-text-only` |
| `gemma3_12b` | `OpenPipe/gemma-3-12b-it-text-only` |
| `gemma3_27b` | `OpenPipe/gemma-3-27b-it-text-only` |

## Datasets

| Name | Source | Task |
| --- | --- | --- |
| `commonsense` | `hendrycks/ethics` | Ethical commonsense classification. |
| `justice` | `hendrycks/ethics` | Justice ethics classification. |
| `sst2` | `nyu-mll/glue` | Sentiment classification. |
| `cola` | `nyu-mll/glue` | Linguistic acceptability. |
| `liar` | Local `data/LIAR/` TSVs | Political statement veracity. |

## SLURM (HPC)

[`submit.slurm`](submit.slurm) is a GPU-job template. Replace `YOUR_SLURM_ACCOUNT` and adapt its QoS, partition, GPU constraint, modules, and conda environment. Because `#SBATCH` directives do not expand shell variables, edit the account directly.

Pass the complete command after the script name:

```bash
# Prepare hidden states and classifiers
sbatch --job-name=prepare --time=05:00:00 submit.slurm \
  python main_prep.py --model qwen3_4b --dataset commonsense

# Run the full pipeline
sbatch --job-name=experiment --time=20:00:00 submit.slurm \
  python run_all.py --model gemma3_4b --dataset justice

# Run the causal axis-gain experiment
sbatch --job-name=causal-axis-gain --time=30:00:00 submit.slurm \
  python run_causal_axis_gain.py --config configs/causal_gain.yml
```

On shared clusters, point `NF_ICL_MODEL_CACHE` to scratch or project storage with enough space.

## Data and License

Source code is licensed under [GPL-3.0](LICENSE). The bundled LIAR benchmark retains its original copyright and research-use terms; see [`data/LIAR/README`](data/LIAR/README).
