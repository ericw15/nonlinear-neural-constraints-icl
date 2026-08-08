import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Union
import numpy as np
import pandas as pd
import torch
from joblib import dump, load, Parallel, delayed
from ruamel.yaml import YAML
from tqdm import trange
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import sys
from configs.settings import BASE_CHAT_TEMPLATE, CONFIG_DIR, MODEL_ALIASES


def seed_everything(seed: int) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed (int): The random seed to use.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def load_yaml(file_path: Union[Path, str]) -> Dict:
    yaml = YAML()
    yaml.preserve_quotes = True
    with open(file_path, 'r', encoding='utf-8') as file:
        yaml_dict = yaml.load(file)
    return yaml_dict


def load_exp_cfg(model_name: str, pc_number: int = 3, clf='default'):
    cfg = load_yaml(CONFIG_DIR / "nf_exp1.yml")

    cfg['model_name'] = MODEL_ALIASES.get(model_name, model_name)
    if clf == 'default':
        clf = cfg['clf']
    else:
        cfg['clf'] = clf

    if clf == 'pcascore':
        cfg['pc_number'] = pc_number
    elif clf == 'lr':
        cfg['pc_number'] = None
    else:
        raise ValueError(f"Unknown classifier: {clf}")
    cfg = SimpleNamespace(**cfg)
    return cfg


def _check_cuda():
    assert torch.cuda.is_available(), "CUDA is not available"
    torch.zeros(1, device='cuda')  # will throw if GPU is in a bad state


def _print_device_map(model):
    """Print per-GPU layer distribution and memory usage after model loading."""
    if not hasattr(model, 'hf_device_map'):
        return
    from collections import Counter
    device_map = model.hf_device_map
    counts = Counter(str(v) for v in device_map.values())

    print(f"── Device map ({len(device_map)} modules across {len(counts)} device(s)) ──")
    for dev, n in sorted(counts.items()):
        print(f"  device {dev}: {n} modules")

    # Show which layer index ranges landed on each device
    layer_devices = {}
    for name, dev in device_map.items():
        # match patterns like model.layers.31, model.model.layers.0
        parts = name.split('.')
        for i, p in enumerate(parts):
            if p == 'layers' and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_devices[int(parts[i + 1])] = str(dev)
                break
    if layer_devices:
        from itertools import groupby
        sorted_layers = sorted(layer_devices.items())
        ranges = []
        for dev, group in groupby(sorted_layers, key=lambda x: x[1]):
            idxs = [g[0] for g in group]
            ranges.append(f"  layers {idxs[0]}-{idxs[-1]} → device {dev}")
        print("  Layer placement:")
        for r in ranges:
            print(r)

    # Per-GPU memory after loading
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1024 ** 3
        total = torch.cuda.get_device_properties(i).total_memory / 1024 ** 3
        print(f"  GPU {i}: {alloc:.1f} / {total:.1f} GiB allocated")


def load_lm(model_name_or_path):
    _check_cuda()
    cfg_path = CONFIG_DIR / "nf_exp1.yml"
    cfg = load_yaml(cfg_path)
    padding_side = cfg.get("padding_side", "left")  # should be 'left'
    cache_root = os.environ.get("NF_ICL_MODEL_CACHE") or cfg.get("cache_dir")
    cache_dir = str(Path(cache_root).expanduser() / "downloaded_models") if cache_root else None
    if cache_dir:
        print("Loading model:", model_name_or_path, 'from:', cache_dir)
        os.makedirs(cache_dir, exist_ok=True)

    config = AutoConfig.from_pretrained(model_name_or_path, cache_dir=cache_dir)
    dtype = getattr(config, 'dtype', None)
    if dtype is None or dtype == torch.float32:
        dtype = torch.bfloat16
    # "balanced" spreads layers evenly across GPUs, keeping GPU 0 free enough for
    # lm_head + activation tensors during forward.  "balanced_low_0" under-fills GPU 0
    # but causes OOM on the last GPU when models barely fit (e.g. 27B on 2×24 GiB).
    device_map = "balanced" if torch.cuda.device_count() > 1 else "auto"
    load_kwargs = dict(dtype=dtype, device_map=device_map, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, padding_side=padding_side, cache_dir=cache_dir)
    if tokenizer.chat_template is None:
        # Base checkpoints have no chat template. Use a special-token-free, lm-eval-harness
        # style plain few-shot template instead of borrowing the instruct one, so the base
        # model isn't fed role tokens it never trained on. See BASE_CHAT_TEMPLATE.
        tokenizer.chat_template = BASE_CHAT_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side

    print('Padding side is set to', tokenizer.padding_side)
    torch.set_grad_enabled(False)
    seed_everything(42)
    return model, tokenizer


@torch.inference_mode()
def generate_text(
        model,
        tokenizer,
        prompts,
        max_new_tokens=50,
        temperature=0.7,
        do_sample=True,
        keep_new=False,
        batch_size=8,
        verbose=True,
        skip_special_tokens=False,
):
    # If prompt is a string, convert it to a list to support batching.
    is_single = False
    if isinstance(prompts, str):
        prompts = [prompts]
        is_single = True

    total_length = len(prompts)
    i = 0
    outputs = []
    generated_texts = []

    with trange(0, total_length, batch_size, desc="Generate all texts", disable=not verbose) as pbar:
        pbar.reset(total=total_length)

        while i < total_length:
            success = False
            while not success:
                try:
                    current_batch_end = min(i + batch_size, total_length)

                    gen_inputs = tokenizer(prompts[i:current_batch_end], return_tensors="pt", padding=True).to(model.device)
                    output = model.generate(
                        **gen_inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=do_sample,
                        temperature=temperature,
                    )
                    success = True
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    new_batch_size = max(batch_size // 2, 1)
                    if new_batch_size == batch_size:
                        raise RuntimeError("Ran out of memory even with batch_size=1. Cannot proceed.")
                    print(f"OutOfMemoryError. Reducing batch_size from {batch_size} to {new_batch_size} and retrying.")
                    batch_size = new_batch_size

            output = list(output.detach().cpu())
            outputs.extend(output)
            for idx, out in enumerate(output):
                if keep_new:
                    input_len = gen_inputs["input_ids"].shape[1]
                    gen_text = tokenizer.decode(out[input_len:], skip_special_tokens=skip_special_tokens)
                else:
                    gen_text = tokenizer.decode(out, skip_special_tokens=skip_special_tokens)
                generated_texts.append(gen_text)

            i = current_batch_end
            pbar.update(current_batch_end - pbar.n)

    assert len(generated_texts) == len(prompts), f"Expected {len(prompts)} generated texts, but got {len(generated_texts)}"
    # If the original input was a single string, return a single string.
    if is_single:
        return generated_texts[0]
    return generated_texts


def safe_dump(obj, file, fmt='zlib', level=3):
    try:
        dump(obj, file, compress=(fmt, level))  # 'lzma', 'lz4'
    except ValueError:
        dump(obj, file, compress=('zlib', 3))
    except FileNotFoundError:
        os.makedirs(os.path.dirname(file), exist_ok=True)
        dump(obj, file, compress=(fmt, level))
    except OSError:
        print(f"[dump error] {file}, renaming to {file}_tmp")
        dump(obj, f'{file}_tmp', compress=(fmt, level))


def parallel_load(file_paths: List[str], n_jobs: int = -1) -> List[object]:
    """Parallel load of multiple joblib files.
    :param file_paths: List of joblib file paths.
    :param n_jobs: Number of parallel workers (-1 = use all cores).
    """
    def safe_load(path):
        try:
            return load(path)
        except Exception as e:
            print(f"[load error] {path}: {e}")
            return None

    debugging = (os.getenv('PYCHARM_HOSTED') == '1' and os.getenv('PYDEVD_LOAD_VALUES_ASYNC') is not None) or sys.gettrace() is not None
    actual_n_jobs = 1 if debugging else n_jobs
    results = Parallel(n_jobs=actual_n_jobs)(delayed(safe_load)(path) for path in file_paths)
    return results



def extract_assistant_header(tokenizer, tokenize=False):
    msg = [{"role": "user", "content": ""}]
    prompt_with_trigger = tokenizer.apply_chat_template(msg, add_generation_prompt=True, tokenize=tokenize, enable_thinking=False)
    prompt_without_trigger = tokenizer.apply_chat_template(msg, add_generation_prompt=False, tokenize=tokenize, enable_thinking=False)
    assistant_header = prompt_with_trigger[len(prompt_without_trigger):]
    return assistant_header


def binarize(x):
    if np.isscalar(x):
        return 1 if x >= 0 else 0
    return (x >= 0).astype(int)


def find_tags_indices(tokens, tags):
    """
    Find occurrences of multiple tags in a single pass through the token sequence.

    Args:
        tokens (torch.Tensor): A 1D tensor of token IDs.
        tags (List[Tuple[str, torch.Tensor]]): A list of tuples where each tuple is
            (tag_name, tag_token_tensor), e.g., ("[INST]", tensor([733, 16289, 28793])).

    Returns:
        occurrences (Dict[str, List[Tuple[int, int]]]): A dictionary where each key is a tag name
            and the value is a list of tuples (start_index, end_index) where the tag was found.
    """
    occurrences = {tag_name: [] for tag_name, _ in tags}
    i = 0
    while i < len(tokens):
        match_found = False
        for tag_name, tag_tokens in tags:
            tag_len = len(tag_tokens)
            if tag_len == 0:
                continue
            if i + tag_len <= len(tokens) and (tokens[i:i + tag_len] == tag_tokens).all():
                occurrences[tag_name].append((i, i + tag_len))
                i += tag_len
                match_found = True
                break
        if not match_found:
            i += 1
    return occurrences


def open_memmap_tensor(path, dtype, shape, writable=False):
    """File-backed tensor, like np.lib.format.open_memmap but for torch."""
    path = Path(path)
    if not writable and not path.exists():
        raise FileNotFoundError(f"Memmap file not found: {path}")
    nbytes = int(np.prod(shape)) * torch.tensor([], dtype=dtype).element_size()
    storage = torch.UntypedStorage.from_file(str(path), shared=writable, nbytes=nbytes)
    return torch.empty([], dtype=dtype).set_(storage).reshape(shape)


def parse_torch_dtype(s: str) -> torch.dtype:
    """'torch.bfloat16' → torch.bfloat16"""
    return getattr(torch, str(s).split('.')[-1])


class ExperimentStore:
    """Lazy accessor for neurofeedback experiment results (memmap hiddens + npz scores)."""

    def __init__(self, save_dir):
        self.dir = Path(save_dir)
        with np.load(self.dir / "metadata.npz") as meta:
            self.record_layers = meta['record_layers']
            self.save_indices = meta['save_indices']
            self._h_shape = tuple(meta['hiddens_shape'])
            self._h_dtype = parse_torch_dtype(meta['hiddens_dtype'])
            # target_layers: which layers occupy axis=2 of hiddens/scores arrays.
            if 'target_layers' in meta:
                self.target_layers = meta['target_layers']
            else:
                self.target_layers = np.arange(self._h_shape[2])  # old data has all num_hidden_layers
        # Maps absolute layer number → axis=2 position (works for both old and new data)
        self.layer_to_idx = {int(l): i for i, l in enumerate(self.target_layers)}

    def hiddens(self, axis):
        """Readonly memmap tensor, shape stored in metadata."""
        return open_memmap_tensor(self.dir / f"hiddens_{axis}.bin", self._h_dtype, self._h_shape)

    def scores(self, axis):
        """Scores dict with keys: all_example_est_probs, label_scores, original_scores, exp_idx."""
        with np.load(self.dir / f"scores_{axis}.npz") as f:
            return dict(f)

    @property
    def axes(self):
        """Discover available axes from score files on disk."""
        return sorted(p.stem.removeprefix("scores_") for p in self.dir.glob("scores_*.npz"))


def format_pvalue(p):
    """Format p-value as p = 0.xx, p < 0.05, p < 0.01, p < 0.001, or p < 1e-N (down to a minimum of p < 1e-9)."""
    if p >= 0.05:
        return f'p = {p:.2f}'
    elif p >= 0.01:
        return 'p < 0.05'
    elif p >= 0.001:
        return 'p < 0.01'
    elif p >= 1e-4:
        return 'p < 0.001'
    elif p >= 1e-9:
        exp = int(-np.floor(np.log10(p)))
        return fr'$p < 10^{{-{exp}}}$'
    else:
        return r'$p < 10^{-9}$'
