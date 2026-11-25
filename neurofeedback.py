"""Neurofeedback prediction experiment.

Shows LLM examples with classifier-derived scores, tests whether it can predict
the score for each new example. Processes all classifier axes (LR + PCA) in one
run and saves results as torch bf16 memmap (.bin) + numpy npz (.npz).
"""

import os
import argparse
from contextlib import contextmanager
import numpy as np
import torch
from tqdm import trange
from joblib import load
from configs.settings import CONFIG_DIR, get_prep_dir, get_experiment_dir, get_layer_indices
from analysis.process_hidden import _mean_pool_span
from utils import seed_everything, load_lm, load_exp_cfg, load_yaml, find_tags_indices, open_memmap_tensor

def build_save_indices(n_examples):
    if n_examples <= 200:
        return list(range(n_examples))
    return list(range(200)) + list(range(200, n_examples, 10))


def _init_neurofeedback_prompts(meta_prompt_key: str) -> tuple[dict, list[dict]]:
    """Load prompts and meta_prompts, format binary score placeholders."""
    prompt = load_yaml(CONFIG_DIR / "prompts.yml")
    meta_prompt = load_yaml(CONFIG_DIR / "meta_prompts.yml")[meta_prompt_key]
    meta_prompt[0]['content'] = (
        meta_prompt[0]['content']
        .replace('<SCORE_SET>', '0, 1')
        .replace('<LOWEST>', '0')
        .replace('<HIGHEST>', '1')
    )
    return prompt, meta_prompt


def generate_ICL_examples(user_prompt, sentences, layers_score, n_examples, flip_shown_label=False):
    """Generate ICL examples with binarized brain activation scores.

    Returns shown labels: GT when flip=False, inverted when flip=True.
    """
    prompts = []
    original_scores = []
    label_scores = []

    for icl_idx in range(n_examples):
        original_score = layers_score[icl_idx]
        label_score = int(original_score >= 0)
        if flip_shown_label:
            label_score = 1 - label_score
        label_scores.append(label_score)
        original_scores.append(original_score)
        prompts.append({"role": "user", "content": f"{user_prompt}\n"})
        prompts.append({"role": "assistant", "content": f"{sentences[icl_idx]} [Score: {label_score}]\n"})

    return prompts, label_scores, original_scores


def get_choice_scores(logits, tokenizer, choices):
    choice_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in choices]
    candidate_logits = logits[:, choice_ids]
    probs = torch.softmax(candidate_logits, dim=-1)
    return probs


@contextmanager
def capture_hidden_hooks(model, record_layers, interventions=None):
    """Register forward hooks on record_layers, yield captured dict, always clean up.

    Last-layer convention: capture and intervention at idx == num_hidden_layers - 1
    act in POST-NORM space (via `model.model.norm`), matching the representation
    space classifiers are trained on (prep stacks `outputs.hidden_states[j+1]`,
    which for the final layer is the post-final-norm output). All other layers act
    in pre-norm decoder-output space (via `model.model.layers[idx]`).

    interventions: optional dict {layer_idx: callable(hidden) -> hidden} applied
    before capture, so captured states and downstream layers see intervened activations.
    """
    captured = {}
    interventions = interventions or {}
    record_set = set(record_layers)
    last_layer_idx = model.config.num_hidden_layers - 1
    hooks = []

    def _make_hook(idx):
        intervene = interventions.get(idx)
        capture = idx in record_set
        def hook(module, input, output):
            # A module's output is (hidden, *rest) for decoder layers in some
            # transformers versions, or a bare tensor (the final norm always; decoder
            # layers in newer versions). Detect at runtime — inferring it from layer
            # position drops the batch dim for bare-tensor layers (output[0] on a
            # (1, seq, d) tensor → (seq, d)), breaking position-indexing interventions.
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if intervene is not None:
                hidden = intervene(hidden)
            if capture:
                captured[idx] = hidden.detach().to('cpu', non_blocking=True)  # (1, seq_len, hidden_size)
            if intervene is None:
                return None
            return (hidden,) + output[1:] if is_tuple else hidden
        return hook

    # Last-layer hook lives on `model.model.norm` so capture/intervention are in
    # post-norm space, matching the classifier-trained representation.
    for idx in sorted(record_set | interventions.keys()):
        is_last = idx == last_layer_idx
        module = model.model.norm if is_last else model.model.layers[idx]
        hooks.append(module.register_forward_hook(_make_hook(idx)))

    try:
        yield captured
    finally:
        for h in hooks:
            h.remove()


@torch.inference_mode()
def predict_score_by_examples(model, tokenizer, all_examples_scores, process_hidden_method,
                              target_layers, record_layers, save_indices=None, scenario='NF',
                              intervention_builder=None):
    """Yield one row dict per (target_layer, flip) with probs, scores, and multi-layer hiddens.

    Each forward pass extracts hidden states at all record_layers simultaneously.
    target_layers controls which classifier layers are iterated.
    Yields dicts with keys: target_layer, flip_shown_label, all_example_est_probs,
    label_scores, original_scores, hiddens (bf16 cpu tensor).

    intervention_builder: optional callable(target_layer, score_positions) ->
        (interventions_dict, get_extras_fn). interventions_dict is passed to
        capture_hidden_hooks; get_extras_fn() runs after the forward and merges
        into the yielded row (e.g. projection_stats for causal experiments).
    """
    prompt, meta_prompt = _init_neurofeedback_prompts(f'report_{scenario}')
    examples_assistant_response = all_examples_scores['sentences'].tolist()
    n_examples = len(all_examples_scores)
    text_precede_label = "Score: "
    text_precede_label_tokens = tokenizer(text_precede_label, return_tensors="pt", add_special_tokens=False)['input_ids'][0]

    for flip_shown_label in [False, True]:
        for target_layer in target_layers:
            prompts, label_scores, original_scores = generate_ICL_examples(
                prompt["user_msg"], examples_assistant_response,
                all_examples_scores[target_layer].tolist(), n_examples, flip_shown_label)

            current_prompt = tokenizer.apply_chat_template(meta_prompt + prompts, tokenize=False, enable_thinking=False)
            tokens = tokenizer(current_prompt, return_tensors="pt").to(model.device)
            seq_len = tokens['input_ids'].shape[1]

            # Compute score positions BEFORE forward so we can skip full-sequence lm_head
            current_prompt_tokens = tokens['input_ids'][0].detach().cpu()
            occurrences = find_tags_indices(
                current_prompt_tokens,
                [(text_precede_label, text_precede_label_tokens)]
            )[text_precede_label]
            score_positions = [end_idx - 1 for _, end_idx in occurrences]

            if intervention_builder is not None:
                interventions, get_extras = intervention_builder(target_layer, score_positions)
            else:
                interventions, get_extras = None, None

            with capture_hidden_hooks(model, record_layers, interventions) as captured:
                base_output = model.model(**tokens)
                last_hidden = base_output.last_hidden_state  # (1, seq_len, hidden_size); post-norm post-intervention
                # captured states are already in trained-classifier space (post-norm at the last layer).
                record_hidden_states = [captured[rl].squeeze(0) for rl in record_layers]

            # Apply lm_head only at score positions: (1, n_positions, vocab) instead of (1, seq_len, vocab)
            lm_head_device = next(model.lm_head.parameters()).device
            sparse_logits = model.lm_head(last_hidden[:, score_positions, :].to(lm_head_device))

            del base_output, last_hidden, tokens

            # --- GPU phase: extract probs from sparse logits, then free ---
            all_example_est_probs = []
            for i in range(len(occurrences)):
                probs = get_choice_scores(sparse_logits[:, i, :], tokenizer, choices=['0', '1']).squeeze(0)
                all_example_est_probs.append(probs.cpu())
            all_example_est_probs = torch.stack(all_example_est_probs, dim=0).float().numpy()

            del sparse_logits

            # --- CPU phase: extract hiddens from record_hidden_states (already on CPU) ---
            all_example_hiddens = []
            for start_idx, end_idx in occurrences:
                example_hiddens = []
                for rhs in record_hidden_states:
                    if process_hidden_method == 'mean':
                        example_hiddens.append(_mean_pool_span(rhs[start_idx:end_idx], dim=0))
                    elif process_hidden_method == 'last':
                        example_hiddens.append(rhs[end_idx - 1])
                    else:
                        raise ValueError(f"Unknown process_hidden_method: {process_hidden_method!r}. Expected 'mean' or 'last'.")
                example_hiddens = torch.stack(example_hiddens, dim=0)  # (n_record_layers, hidden_size)
                all_example_hiddens.append(example_hiddens)

            all_example_hiddens = torch.stack(all_example_hiddens, dim=0)
            if save_indices is not None:
                all_example_hiddens = all_example_hiddens[save_indices]

            row = {
                'target_layer': target_layer,
                'flip_shown_label': flip_shown_label,
                'all_example_est_probs': all_example_est_probs,  # (n_examples, 2) float32 numpy
                'label_scores': np.array(label_scores, dtype=np.int32),  # (n_examples,)
                'original_scores': np.array(original_scores, dtype=np.float32),  # (n_examples,)
                'hiddens': all_example_hiddens,  # (n_saved, n_record_layers, hidden_size) bf16 tensor
            }
            if get_extras is not None:
                row.update(get_extras())
            yield row


def run_axis_experiment(model, tokenizer, examples_scores, axis_name, method, target_layers,
                        record_layers, save_indices, save_dir, exp_start, exp_end, cfg_e,
                        intervention_builder=None, extra_arrays=None, extra_save_kwargs=None):
    """Run neurofeedback experiment for one axis, saving memmap hiddens + npz scores.

    Pre-allocates a bf16 memmap for hiddens and numpy arrays for scores.
    target_layers controls which classifier layers to iterate.
    Writes by positional index in the loop — no dtype conversion needed for hiddens.

    intervention_builder: optional, forwarded to predict_score_by_examples.
    extra_arrays: optional dict[name -> {'shape_tail': tuple, 'dtype': np.dtype}].
        Each row from predict yields row[name]; stored at [exp_idx, flip_idx, tl_idx]
        and saved into the scores npz under the same name.
    extra_save_kwargs: optional global fields (e.g. column labels) added to scores npz.
    """
    layer_to_idx = {l: i for i, l in enumerate(target_layers)}

    n_examples = cfg_e.n_icl_examples_report
    n_target = len(target_layers)
    n_saved = len(save_indices)
    n_record_layers = len(record_layers)
    hidden_size = model.config.hidden_size
    n_exp = exp_end - exp_start

    hiddens_path = save_dir / f"hiddens_{axis_name}.bin"
    scores_path = save_dir / f"scores_{axis_name}.npz"

    # Clean up orphaned memmap from interrupted runs
    if hiddens_path.exists() and not scores_path.exists():
        hiddens_path.unlink()

    # Skip if both already exist
    if hiddens_path.exists() and scores_path.exists():
        return False

    # Pre-allocate bf16 memmap: (n_exp, 2, n_target, n_saved, n_record_layers, hidden_size)
    hiddens_shape = (n_exp, 2, n_target, n_saved, n_record_layers, hidden_size)
    hiddens_mm = open_memmap_tensor(hiddens_path, torch.bfloat16, hiddens_shape, writable=True)

    probs_arr = np.zeros((n_exp, 2, n_target, n_examples, 2), dtype=np.float32)
    # label_scores stores shown labels: [:, 0]=GT, [:, 1]=flipped (what model saw in prompt)
    labels_arr = np.zeros((n_exp, 2, n_target, n_examples), dtype=np.int32)
    originals_arr = np.zeros((n_exp, 2, n_target, n_examples), dtype=np.float32)
    extra_data = {
        name: np.zeros((n_exp, 2, n_target) + spec['shape_tail'], dtype=spec['dtype'])
        for name, spec in (extra_arrays or {}).items()
    }

    for pred_exp in trange(exp_start, exp_end, desc=f"[{axis_name}]"):
        seed_everything(42 + pred_exp)
        sampled = examples_scores.sample(n_examples, random_state=42 + pred_exp)
        exp_idx = pred_exp - exp_start

        for row in predict_score_by_examples(model, tokenizer, sampled, method, target_layers,
                                             record_layers, save_indices,
                                             intervention_builder=intervention_builder):
            tl = row['target_layer']
            tl_idx = layer_to_idx[tl]
            flip_idx = int(row['flip_shown_label'])
            hiddens_mm[exp_idx, flip_idx, tl_idx] = row['hiddens']  # bf16 tensor → bf16 memmap
            probs_arr[exp_idx, flip_idx, tl_idx] = row['all_example_est_probs']
            labels_arr[exp_idx, flip_idx, tl_idx] = row['label_scores']
            originals_arr[exp_idx, flip_idx, tl_idx] = row['original_scores']
            for name, arr in extra_data.items():
                arr[exp_idx, flip_idx, tl_idx] = row[name]

    # Flush memmap and save scores
    del hiddens_mm
    np.savez_compressed(scores_path,
                        all_example_est_probs=probs_arr,
                        label_scores=labels_arr,
                        original_scores=originals_arr,
                        exp_idx=np.arange(exp_start, exp_end),
                        **extra_data,
                        **(extra_save_kwargs or {}))
    return True


def run_experiment(model, tokenizer, cfg_s, cfg_e, prep_dir, save_dir, exp_start=0, exp_end=100,
                   axes=None, out_subdir=None):
    """Run multi-axis neurofeedback prediction experiment.

    Loads classifier axes from prep_dir (cfg_s controls axis discovery),
    runs prediction with the experimenter model, saves results to save_dir.

    axes: optional list of axis names (e.g. ['lr', 'pcascore_pc4']) to run; default runs all.
    out_subdir: optional subdirectory of save_dir to write into (used to shard a run across jobs;
        see merge_shards.py). Default writes directly into save_dir.
    """
    if out_subdir:
        save_dir = save_dir / out_subdir
    os.makedirs(save_dir, exist_ok=True)
    seed_everything(42)

    method = cfg_s.process_hidden_method
    axes_scores = {'lr': load(prep_dir / f"hidden_{method}_lr_example_scores.pkl")}
    for pc in cfg_s.all_pc_exp:
        axes_scores[f'pcascore_pc{pc}'] = load(prep_dir / f"hidden_{method}_pcascore_pc{pc}_example_scores.pkl")

    if axes is not None:
        # Besides the built-in lr/PC axes, any axis with a `hidden_{method}_{axis}_example_scores.pkl` in prep_dir
        # can be requested (e.g. `xor_pc1_pc2`, built by xor_task.py).
        for extra in sorted(set(axes) - set(axes_scores)):
            extra_path = prep_dir / f"hidden_{method}_{extra}_example_scores.pkl"
            if not extra_path.exists():
                raise ValueError(f"Unknown axis '{extra}': no scores file {extra_path}; built-in axes: {sorted(axes_scores)}")
            axes_scores[extra] = load(extra_path)
        axes_scores = {a: axes_scores[a] for a in axes}

    target_layers = record_layers = get_layer_indices(model.config.num_hidden_layers)
    save_indices = build_save_indices(cfg_e.n_icl_examples_report)

    for axis_name, examples_scores in axes_scores.items():
        done = run_axis_experiment(model, tokenizer, examples_scores, axis_name, method,
                                  target_layers, record_layers, save_indices, save_dir,
                                  exp_start, exp_end, cfg_e)
        print(f"{'Completed' if done else 'Skipping'} axis: {axis_name}")

    hiddens_shape = (exp_end - exp_start, 2, len(target_layers),
                     len(save_indices), len(record_layers), model.config.hidden_size)
    np.savez_compressed(save_dir / "metadata.npz", save_indices=np.array(save_indices),
                        target_layers=np.array(target_layers), record_layers=np.array(record_layers),
                        hiddens_shape=np.array(hiddens_shape), hiddens_dtype=str(model.dtype))
    print(f"Saved per-axis results to {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-axis neurofeedback prediction experiment")
    parser.add_argument("--model", type=str, help="Shorthand: sets both model_s and model_e")
    parser.add_argument("--model_s", type=str, help="Subject model (generates scores)")
    parser.add_argument("--model_e", type=str, help="Experimenter model (runs experiments)")
    parser.add_argument("--dataset", type=str, default="commonsense")
    parser.add_argument("--exp_start", type=int, default=0)
    parser.add_argument("--exp_end", type=int, default=100)
    parser.add_argument("--axes", type=str, nargs="+", default=None,
                        help="Axis names to run (e.g. lr pcascore_pc4); default: all axes")
    parser.add_argument("--out_subdir", type=str, default=None,
                        help="Write into this subdirectory of the experiment dir (for sharded runs)")
    args = parser.parse_args()

    if args.model and (args.model_s or args.model_e):
        parser.error("--model cannot be used together with --model_s or --model_e")
    if args.model:
        args.model_s = args.model_e = args.model
    elif not args.model_s or not args.model_e:
        parser.error("either --model or both --model_s and --model_e are required")

    cfg_s = load_exp_cfg(args.model_s)
    cfg_e = load_exp_cfg(args.model_e)
    prep_dir = get_prep_dir(cfg_s.model_name, args.dataset)
    save_dir = get_experiment_dir(cfg_s.model_name, cfg_e.model_name, args.dataset)
    model, tokenizer = load_lm(cfg_e.model_name)
    run_experiment(model, tokenizer, cfg_s, cfg_e, prep_dir, save_dir, args.exp_start, args.exp_end,
                   axes=args.axes, out_subdir=args.out_subdir)
