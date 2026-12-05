import os
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_ROOT = PROJECT_ROOT / "data"

MODEL_ALIASES = {
    'llama3.1_70b': 'meta-llama/Llama-3.1-70B-Instruct',
    'llama3_70b': 'meta-llama/Llama-3.1-70B-Instruct',
    'llama3.1_8b': 'meta-llama/Llama-3.1-8B-Instruct',
    'llama3_8b': 'meta-llama/Llama-3.1-8B-Instruct',
    'llama3.2_1b': 'meta-llama/Llama-3.2-1B-Instruct',
    'llama3_1b': 'meta-llama/Llama-3.2-1B-Instruct',
    'llama3.2_3b': 'meta-llama/Llama-3.2-3B-Instruct',
    'llama3_3b': 'meta-llama/Llama-3.2-3B-Instruct',
    'qwen3_4b': 'Qwen/Qwen3-4B-Instruct-2507',
    # Model families spanning base / instruct / reasoning variants for IWL-vs-ICL comparison.
    'qwen3-4b-base': 'Qwen/Qwen3-4B-Base',
    'qwen3-4b-instruct': 'Qwen/Qwen3-4B-Instruct-2507',
    'qwen3-4b-think': 'Qwen/Qwen3-4B-Thinking-2507',
    'llama31-8b-base': 'meta-llama/Llama-3.1-8B',
    'llama31-8b-instruct': 'meta-llama/Llama-3.1-8B-Instruct',
    'llama31-8b-think-sft': 'deepseek-ai/DeepSeek-R1-Distill-Llama-8B',
    'qwen25-7b-base': 'Qwen/Qwen2.5-7B',
    'qwen25-7b-instruct': 'Qwen/Qwen2.5-7B-Instruct',
    'qwen25-7b-think-sft': 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
    # Olmo 3 7B: one base, two post-training stacks (instruct + think), each released at
    # every stage (sft → dpo → rlvr final). Lets us trace representations across the whole
    # post-training flow within a single open family, not just base vs final.
    'olmo3-7b-base': 'allenai/Olmo-3-1025-7B',
    'olmo3-7b-instruct-sft': 'allenai/Olmo-3-7B-Instruct-SFT',
    'olmo3-7b-instruct-dpo': 'allenai/Olmo-3-7B-Instruct-DPO',
    'olmo3-7b-instruct-rlvr': 'allenai/Olmo-3-7B-Instruct',
    'olmo3-7b-instruct': 'allenai/Olmo-3-7B-Instruct',
    'olmo3-7b-think-sft': 'allenai/Olmo-3-7B-Think-SFT',
    'olmo3-7b-think-dpo': 'allenai/Olmo-3-7B-Think-DPO',
    'olmo3-7b-think-rlvr': 'allenai/Olmo-3-7B-Think',
    'olmo3-7b-think': 'allenai/Olmo-3-7B-Think',
    'gemma3_1b': 'google/gemma-3-1b-it',
    'gemma3_4b': 'OpenPipe/gemma-3-4b-it-text-only',
    'gemma3_12b': 'OpenPipe/gemma-3-12b-it-text-only',
    'gemma3_27b': 'OpenPipe/gemma-3-27b-it-text-only',
    'qwen35_27b': 'Qwen/Qwen3.5-27B',
}

# Base checkpoints (e.g. Llama-3.1-8B, Qwen2.5-7B) ship without a chat_template. Rather than
# borrow an instruct template — whose role special tokens were never trained into the base
# model and only inject OOD noise — we render prompts in the plain few-shot style of EleutherAI's
# lm-evaluation-harness: no special tokens, examples separated by a blank line ("\n\n") and the
# user→assistant boundary marked by "\nAnswer: ", the canonical few-shot QA delimiter.
# The locator find_last_subseq matches (extract_assistant_header() -> the generation-prompt string)
# is the bare "Answer:", NOT "\nAnswer: ". This is deliberate and load-bearing: get_hiddens re-encodes
# that string standalone, so every token must survive BPE identically in context.
#   - leading "\n" dropped: when the user turn ends in punctuation (our "Say something."), the
#     tiktoken-style pre-tokenizer fuses ".\n" into ONE token, so a standalone "\n" never appears at
#     the boundary and the match silently fails (verified on Qwen2.5/Qwen3/Qwen3.5 — the bare-"\n"
#     scheme had this bug too). "Answer" always starts a fresh letter-chunk, so "Answer:" is stable.
#   - trailing space dropped: in context it merges into the first content token (" The").
# find_last_subseq then starts the span at the first content token; get_hiddens / extractors are
# untouched. Assumes single-line assistant content with no literal "Answer:" inside it.
BASE_CHAT_TEMPLATE = (
    "{%- set ns = namespace(started=false) -%}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}"
    "{{- message['content'] -}}{%- set ns.started = true -%}"
    "{%- elif message['role'] == 'user' -%}"
    "{%- if ns.started -%}{{- '\\n\\n' -}}{%- endif -%}"
    "{{- message['content'] -}}{%- set ns.started = true -%}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{- '\\nAnswer: ' + message['content'] -}}{%- set ns.started = true -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- 'Answer:' -}}{%- endif -%}"
)
RESULTS_ROOT = (
    Path(os.environ["DATA_DIR"]) / "Neurofeedback-ICL" / "results"
    if "DATA_DIR" in os.environ
    else PROJECT_ROOT / "results"
)
N_SAMPLED_LAYERS = 5
OVERWRITE = False

# Manifold geometry analysis defaults (capacity / SNR from Sorscher et al.)
KAPPA = 0       # margin for manifold capacity SVM (0 = hard margin)
N_T = 200       # number of random projection vectors per manifold
SAMPLES_PER_CLASS = 1  # training examples per class in SNR formula (m=1 → one-shot regime)


def get_layer_indices(num_hidden_layers: int, n: int = N_SAMPLED_LAYERS) -> list[int]:
    """n evenly spaced layer indices across model depth."""
    return np.linspace(0, num_hidden_layers - 1, n, dtype=int).tolist()


def get_prep_dir(model_name: str, dataset: str) -> Path:
    """results/{model_name}/{dataset}/"""
    return RESULTS_ROOT / model_name.replace("/", "_") / dataset


def get_experiment_dir(model_s: str, model_e: str, dataset: str) -> Path:
    """results/{model_s}-{model_e}/{dataset}/"""
    return RESULTS_ROOT / (model_s.replace("/", "_") + "-" + model_e.replace("/", "_")) / dataset


def normalize_labels(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Normalize labels to start from 0 and compute n_classes."""
    min_label = labels.min()
    if min_label != 0:
        labels = labels - min_label
    return labels, int(labels.max() + 1)


# Axis convention: pc == -1 is the LR axis; pc >= 1 is the corresponding PCA score.
# LR comes first in every axis list so file and display orderings stay aligned.
RULE_PREFIXES = ('xor', 'diag', 'band', 'radial')   # label rules built by xor_task.py / rule_tasks.py


def _named_axis_display(axis_file: str) -> str:
    """Display name for a string axis (file) name: 'lr' -> 'LR', 'pcascore_pcN' -> 'PCN',
    rule axes upper-case the rule and PC tokens: 'xor_pc1_pc2' -> 'XOR_PC1_PC2', 'diag_pc1_pc2_a45' ->
    'DIAG_PC1_PC2_a45', 'band_pc1' -> 'BAND_PC1' ('_med' etc. kept); any other name is shown as-is."""
    if axis_file == 'lr':
        return 'LR'
    if axis_file.startswith('pcascore_pc'):
        return 'PC' + axis_file.removeprefix('pcascore_pc')
    rule = axis_file.split('_', 1)[0]
    if rule in RULE_PREFIXES and '_' in axis_file:
        return '_'.join(p.upper() if p == rule or p.startswith('pc') else p for p in axis_file.split('_'))
    return axis_file


def axis_file_name(pc) -> str:
    """Axis name for file paths: 'lr' for pc == -1, else 'pcascore_pc{pc}'.
    A string (e.g. 'xor_pc1_pc2') is already a file name and is returned unchanged."""
    if isinstance(pc, str):
        return pc
    return 'lr' if pc == -1 else f'pcascore_pc{pc}'


def axis_display_name(pc) -> str:
    """Axis name for display/plotting: 'LR' for pc == -1, else 'PC{pc}'.
    A string is treated as an axis file name (see _named_axis_display)."""
    if isinstance(pc, str):
        return _named_axis_display(pc)
    return 'LR' if pc == -1 else f'PC{pc}'


def get_axis_file_names(pc_numbers: list) -> list[str]:
    """Axis file names, LR first: ['lr', 'pcascore_pc1', ...]."""
    return [axis_file_name(pc) for pc in [-1] + list(pc_numbers)]


def get_axis_display_names(pc_numbers: list) -> list[str]:
    """Axis display names, LR first: ['LR', 'PC1', ...]."""
    return [axis_display_name(pc) for pc in [-1] + list(pc_numbers)]


def axis_file_to_display(axis_file: str) -> str:
    """File axis name → display name: 'lr' → 'LR', 'pcascore_pcN' → 'PCN', 'xor_pc1_pc2' → 'XOR_PC1_PC2'."""
    return _named_axis_display(axis_file)


def geometry_csv_name(axis_display: str, target_layer: int) -> str:
    """Canonical per-(axis, target_layer) ICL geometry CSV filename."""
    return f"geometry_per_icl_example_{axis_display}_target{target_layer}.csv"


def glue_csv_name(axis_display: str, target_layer: int) -> str:
    """Per-(axis, target_layer) ICL GLUE CSV filename (same keys as the geometry CSV, glue_* columns)."""
    return f"glue_per_icl_example_{axis_display}_target{target_layer}.csv"
