"""Shared pieces for the experiments on why some in-context label rules are not learned.

Everything here fixes the same setting as the main experiment: gemma3_4b, commonsense, 'mean' sentence
representations, and prompts built exactly as neurofeedback.predict_score_by_examples builds them.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "OpenPipe/gemma-3-4b-it-text-only"
PREP = Path("results/OpenPipe_gemma-3-4b-it-text-only/commonsense")
EXP = Path("results/OpenPipe_gemma-3-4b-it-text-only-OpenPipe_gemma-3-4b-it-text-only/commonsense")
OUT = Path(os.environ.get("MECHANISM_OUT", EXP / "mechanism"))   # MECHANISM_OUT: write somewhere else (test runs)
LABEL_LAYER = 16

# (axis file name, display name, group): 'works' = learned in context, 'fails' = at or near chance
RULES = [("pcascore_pc2", "PC2", "works"), ("diag_pc1_pc2_a45", "Diagonal 45°", "works"),
         ("pcascore_pc512", "PC512", "fails"), ("band_pc2", "Band on PC2", "fails"),
         ("radial_pc1_pc2", "Radial", "fails"), ("xor_pc1_pc2", "XOR", "fails")]
DISPLAY = {a: d for a, d, _ in RULES}
GROUP = {a: g for a, _, g in RULES}
COLOR = {"works": "#257de0", "fails": "#f47230"}


def score_table(axis: str) -> pd.DataFrame:
    """Per-sentence score at every layer for one rule (1200 sentences); the shown label is int(score >= 0)."""
    from joblib import load
    return load(PREP / f"hidden_mean_{axis}_example_scores.pkl")


def sample_run(table: pd.DataFrame, run: int, n_examples: int) -> pd.DataFrame:
    """The sentences of one run, in prompt order. Same draw as neurofeedback.run_axis_experiment when n_examples=500."""
    return table.sample(n_examples, random_state=42 + run)


def late_accuracy(axis: str, label_layer: int = LABEL_LAYER, last: int = 100):
    """Gemma's accuracy against the shown label over the last `last` examples: (mean, sem over runs)."""
    z = np.load(EXP / f"scores_{axis}.npz"); meta = np.load(EXP / "metadata.npz")
    tl = [int(v) for v in meta["target_layers"]].index(label_layer)
    acc = (z["all_example_est_probs"].argmax(-1) == z["label_scores"])[:, :, tl, -last:].mean((1, 2))
    return float(acc.mean()), float(acc.std(ddof=1) / np.sqrt(len(acc)))


# ---------- model-side helpers (need torch; import inside functions so CPU scripts can import this module) ----------

def load_model(eager_attention: bool = False):
    from utils import load_lm
    model, tokenizer = load_lm(MODEL)
    if eager_attention:   # eager attention returns the attention pattern; the default implementation does not
        configs = [model.config, model.model.config] + [layer.self_attn.config for layer in model.model.layers]
        for c in {id(c): c for c in configs}.values():
            c._attn_implementation = "eager"
    model.eval()
    return model, tokenizer


def build_prompt(tokenizer, sampled: pd.DataFrame, label_layer: int, flip: bool):
    """One ICL prompt. Returns token ids (1, T) and, per example: the position that predicts the label, the label
    token position, the token positions of the sentence, the shown label and the original score."""
    import torch
    from neurofeedback import _init_neurofeedback_prompts, generate_ICL_examples
    from utils import find_tags_indices
    prompt, meta_prompt = _init_neurofeedback_prompts("report_NF")
    sentences = sampled["sentences"].tolist()
    turns, labels, originals = generate_ICL_examples(prompt["user_msg"], sentences, sampled[label_layer].tolist(),
                                                     len(sentences), flip)
    text = tokenizer.apply_chat_template(meta_prompt + turns, tokenize=False, enable_thinking=False)
    enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
    ids = enc["input_ids"]; offsets = enc["offset_mapping"][0].numpy()
    tag = tokenizer("Score: ", return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    occ = find_tags_indices(ids[0], [("Score: ", tag)])["Score: "]
    assert len(occ) == len(sentences), f"found {len(occ)} score tags for {len(sentences)} examples"
    score_pos = np.array([e - 1 for _, e in occ]); label_pos = score_pos + 1
    starts, ends = offsets[:, 0], offsets[:, 1]
    sent_tokens, cursor = [], 0
    for s in sentences:
        s = s.lstrip(); a = text.find(s + " [Score:", cursor)      # the chat template trims leading whitespace only
        assert a >= 0, f"sentence not found in prompt: {s[:60]!r}"
        b = a + len(s.rstrip()); cursor = b
        sent_tokens.append(np.where((ends > a) & (starts < b))[0])
    for k in range(len(sentences)):   # every sentence sits just before its own score tag
        assert len(sent_tokens[k]) and sent_tokens[k][-1] < score_pos[k] and (k == 0 or sent_tokens[k][0] > score_pos[k - 1])
    return dict(input_ids=ids, score_pos=score_pos, label_pos=label_pos, sent_tokens=sent_tokens,
                labels=np.array(labels), originals=np.array(originals, dtype=np.float32))


def choice_ids(tokenizer):
    return [tokenizer.encode(c, add_special_tokens=False)[-1] for c in ("0", "1")]


def forward_probs(model, tokenizer, p):
    """P('0'), P('1') at every example's label-predicting position: (n_examples, 2) float32."""
    import torch
    with torch.inference_mode():
        ids = p["input_ids"].to(model.device)
        last = model.model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
        logits = model.lm_head(last[0, torch.as_tensor(p["score_pos"], device=last.device)].to(model.lm_head.weight.device))
        return torch.softmax(logits[:, choice_ids(tokenizer)].float(), dim=-1).cpu().numpy()


def acc_late(probs, labels, last: int = 100) -> float:
    return float((probs.argmax(-1) == labels)[-last:].mean())
