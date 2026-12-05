# Analysis

Post-hoc analysis and figure generation for hidden-state representations.

**Purpose:** Evaluate optimal classifier performance based on neural activations per layer (`optimal_perf.py`), study geometric properties of the learned representations (`geometry.py`), compare LLM ICL behavior to cognitive models (`cog_icl.py`), and generate diagrams for visualization (`diagram.py`).

## Label Convention

`label_scores` in experiment outputs (`scores_*.npz`) stores **shown labels** — the labels
the model actually saw in the ICL prompt for each condition:

- `label_scores[:, 0, ...]` = ground truth (GT) labels (shown when `flip=False`)
- `label_scores[:, 1, ...]` = flipped labels (shown when `flip=True`)

All downstream analysis evaluates against **shown labels**, not raw GT. This means:
- **Prediction accuracy** (`plot_pred.py`): correct = model predicts the label it was shown
- **Manifold geometry** (`geometry.py`): manifolds split by shown labels per flip condition.
  LR accuracy is computed **per flip condition then averaged** — combining flips creates an
  XOR label structure (same hidden state, opposite labels) that is linearly inseparable
- **Cognitive models** (`cog_icl.py`): trained on shown labels to model LLM's ICL behavior

## Inputs

- Prep outputs from `results/<model>/<dataset>/` (joblib pickles from `main_prep.py`).
- Experiment outputs from `results/<model_s>-<model_e>/<dataset>/` (bf16 memmap + npz from `neurofeedback.py`).

> **Note:** `neurofeedback.py` computes logits via `model.model()` + sparse `model.lm_head()` (bypassing `model.forward()`) for memory efficiency. This is semantically equivalent for Llama/Qwen/Gemma-3 which have no logit post-processing. Models with logit soft-capping (e.g. Gemma-2) would need it replicated.

## Scripts

### Executable Scripts

| Script | Purpose | Key Outputs |
| --- | --- | --- |
| `analyze_axis.py` | Compare LR vs PC axes; ideal observer performance. | `axis_property/*.svg`, `layers_acc_ideal_observer.pkl` |
| `cog_icl.py` | Compare LLM ICL behavior to cognitive models (prototype, exemplar, 1-NN, OGD, Bayesian, Kalman). | `cog_models/cog_logits_*.arrow`, `cog_models/temperature_fits.csv` |
| `diagram.py` | Generate neurofeedback classification diagrams (cluster + decision boundary plots). | `diagrams/nf_classification_diagram.svg` |
| `geometry.py` | Manifold geometry analysis (capacity, radius, dimension, SNR). `--glue` adds GLUE CSVs (see `docs/GLUE_PLAN.md`). | `geometry/*.csv`, `geometry/*.pdf`, `geometry/glue_per_icl_example_*.csv` |
| `optimal_perf.py` | Compute optimal classifier accuracy and d' by layer. | `optimal_perf_hidden_*.csv`, `optimal_test_perf.pdf` |

### Library Modules

| Module | Purpose |
| --- | --- |
| `classifiers.py` | Dual sklearn/torch classifiers (`LogisticRegression`/`TorchLogisticRegression`, `PCAScorer`/`TorchPCAScorer`), `make_classifier()` auto-selector, serialization helpers. |
| `manifold_analysis.py` | Fast PyTorch manifold capacity solver (PGD-based, Chung et al.). |
| `glue_metrics.py` | GLUE capacity and effective geometry (Chou et al.): capacity, effective dimension/radius, utility, anchor alignments. |
| `manifold_snr.py` | Manifold SNR geometry (Sorscher et al.): participation ratio, signal-noise overlap. |
| `online_models.py` | Cognitive models of ICL: `Prototype`, `Exemplar`, `ExemplarAdaptiveSigma`, `NearestNeighbor`, `OnlineGD`, `AdaGradDiag`, `OptimalBayesian`, `StudentTBayesian`, `OptimalLinear`, `DiagOptimalLinear`, `GeometryKalman`. |
| `process_hidden.py` | Hidden-state extraction (`get_hiddens`), dtype-safe mean pooling (`_mean_pool_span`), and classifier training/eval. |
| `stats_fn.py` | Statistical utilities: SNR, confidence intervals, Cohen's d. |

## Usage Examples

```bash
# Analyze LR vs PC axes for a model/dataset
python analysis/analyze_axis.py --model llama3_3b --dataset commonsense

# Generate manifold geometry analysis
python analysis/geometry.py --model llama3_3b --dataset commonsense --layer 15

# Generate classification diagrams
python analysis/diagram.py
```

## Output Locations

All outputs are written to `results/<model>/<dataset>/` subdirectories:
- `axis_property/` — LR vs PC axis analysis figures
- `geometry/` — manifold analysis CSVs and PDFs
- `cog_models/` — cognitive model comparison outputs
- `diagrams/` — classification visualization diagrams
