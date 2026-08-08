# Configs

Experiment configuration and prompt templates.

## Files

| File | Purpose |
| --- | --- |
| `nf_exp1.yml` | Main experiment config loaded by `utils.load_exp_cfg()`. |
| `settings.py` | Shared project/config/data/result roots, stable layer-selection convention (`get_layer_indices`), result path helpers, label normalization, and axis name helpers. |
| `prompts.yml` | Single-block prompt templates (`system`, `user_msg`). |
| `meta_prompts.yml` | Multi-turn system prompts for NF and ICL conditions. |

## nf_exp1.yml Schema

| Field | Type | Description |
| --- | --- | --- |
| `model_name` | str | Default HuggingFace model path. |
| `padding_side` | str | Tokenizer padding side (`"left"`). |
| `cache_dir` | str/null | Optional model-cache root. Leave `null` to use the Hugging Face default cache. |
| `process_hidden_method` | str | Hidden aggregation: `"mean"` or `"last"`. |
| `clf` | str | Default classifier: `"pcascore"` or `"lr"`. |
| `pc_number` | int | Default PC number for PCA classifier. |
| `normalize` | bool | Normalize projection scores. |
| `batch_size` | int | Batch size for hidden extraction. |
| `all_pc_exp` | list[int] | PC numbers to sweep in experiments. |
| `n_icl_examples_report` | int | Number of ICL examples for prediction experiments. |
| `layers` | int/list | Layer selection: `0`=5 quantiles, `-1`=middle, or explicit list. |

## Prompt Placeholders

| Placeholder | Used In | Meaning |
| --- | --- | --- |
| `<SCORE_SET>` | `meta_prompts.yml` | Valid score set, e.g., `0, 1`. |
| `<LOWEST>`, `<HIGHEST>` | `meta_prompts.yml` | Score range bounds. |

## Environment Variables

| Variable | Effect |
| --- | --- |
| `NF_ICL_MODEL_CACHE` | Override `cache_dir`; models are stored in its `downloaded_models/` subdirectory. |
| `DATA_DIR` | Store results under `$DATA_DIR/Neurofeedback-ICL/results/` instead of the repository-local `results/`. |
| `PYCHARM_HOSTED=1` + `PYDEVD_LOAD_VALUES_ASYNC` | Force single-process loading (debugger-friendly). |
| `PYTHONHASHSEED` | Set by `seed_everything()` for reproducibility. |

## Modifying Behavior

- **Change model/classifier**: Edit `nf_exp1.yml` fields or pass CLI args.
- **Add model support**: Layer indices are computed dynamically by `get_layer_indices()` — no per-model config needed.
- **Change prompts**: Edit `prompts.yml` or `meta_prompts.yml`. Preserve placeholders.
