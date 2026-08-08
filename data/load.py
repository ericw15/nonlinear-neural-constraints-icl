import random
import pandas as pd
from datasets import load_dataset as hf_load
from configs.settings import DATA_ROOT
from utils import seed_everything

_LIAR_COLS = ['id', 'label', 'statement', 'subject', 'speaker', 'job',
              'state', 'party', 'barely_true', 'false_cnt', 'half_true',
              'mostly_true', 'pants_fire', 'context']
_LIAR_LABEL_MAP = {'false': 0, 'true': 1}
_MIN_SENTENCE_WORDS = 5
_MAX_SENTENCE_WORDS = 30

_HF_CONFIGS = {
    'sst2': ('nyu-mll/glue', 'sst2', 'sentence', 'label'),
    'cola': ('nyu-mll/glue', 'cola', 'sentence', 'label'),
    'commonsense': ('hendrycks/ethics', 'commonsense', 'input', 'label'),
    'justice': ('hendrycks/ethics', 'justice', 'scenario', 'label'),
}

_ETHICS_SPLIT_FILES = {
    'train': 'train.csv',
    'validation': 'test.csv',
    'test': 'test_hard.csv',
}


def _balanced_split(df, text_col, label_col, n_train, n_test, shuffle, seed=42):
    """Stratified balanced split: shuffle, split by label, collect equal counts, shuffle again."""
    rng = random.Random(seed)
    if shuffle:
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    df_0 = df[df[label_col] == 0].reset_index(drop=True)
    df_1 = df[df[label_col] == 1].reset_index(drop=True)
    n_train_half, n_test_half = n_train // 2, n_test // 2
    need = n_train_half + n_test_half
    assert len(df_0) >= need and len(df_1) >= need, \
        f"Not enough per-label data: label0={len(df_0)}, label1={len(df_1)}, need={need}"

    def collect(d, start, end):
        return [(row[text_col], int(row[label_col])) for _, row in d.iloc[start:end].iterrows()]

    train_examples = collect(df_0, 0, n_train_half) + collect(df_1, 0, n_train_half)
    test_examples = collect(df_0, n_train_half, need) + collect(df_1, n_train_half, need)
    if shuffle:
        rng.shuffle(train_examples)
        rng.shuffle(test_examples)
    return train_examples, test_examples


def _load_liar(data_path, shuffle, n_train, n_test, seed=42):
    """Blend train/valid/test TSVs, keep only true(→1) and false(→0), stratified balanced split."""
    dfs = [pd.read_csv(f'{data_path}/{f}', sep='\t', header=None, names=_LIAR_COLS)
           for f in ['train.tsv', 'valid.tsv', 'test.tsv']]
    df = pd.concat(dfs, ignore_index=True)
    df = df[df['label'].isin(_LIAR_LABEL_MAP)]
    wc = df['statement'].str.split().str.len()
    df = df[wc.between(_MIN_SENTENCE_WORDS, _MAX_SENTENCE_WORDS)]
    df['label_bin'] = df['label'].map(_LIAR_LABEL_MAP)
    return _balanced_split(df, 'statement', 'label_bin', n_train, n_test, shuffle, seed)


def _load_ethics_dataset(hf_subset):
    """Load ETHICS CSVs directly; datasets>=4 rejects the repo's legacy ethics.py loader."""
    base = f"hf://datasets/hendrycks/ethics/data/{hf_subset}"
    data_files = {split: f"{base}/{filename}" for split, filename in _ETHICS_SPLIT_FILES.items()}
    return hf_load('csv', data_files=data_files)


def _load_hf_dataset(hf_name, hf_subset, text_col, label_col, shuffle, n_train, n_test, seed=42):
    """Blend all HF splits, stratified balanced split: equal label 0/1 in each partition."""
    if hf_name == 'hendrycks/ethics':
        ds = _load_ethics_dataset(hf_subset)
    else:
        ds = hf_load(hf_name, hf_subset)
    # Blend all splits, drop invalid labels (GLUE test has label=-1)
    df = pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)
    df = df[df[label_col].isin([0, 1])]
    wc = df[text_col].str.split().str.len()
    df = df[wc.between(_MIN_SENTENCE_WORDS, _MAX_SENTENCE_WORDS)]
    return _balanced_split(df, text_col, label_col, n_train, n_test, shuffle, seed)


def load_dataset(dataset_name):
    seed_everything(42)  # for shuffle dataset; keep unchanged
    if dataset_name == 'liar':
        train_ex, test_ex = _load_liar(DATA_ROOT / 'LIAR', shuffle=True, n_train=2600, n_test=1200)
    elif dataset_name in _HF_CONFIGS:
        hf_name, hf_subset, text_col, label_col = _HF_CONFIGS[dataset_name]
        train_ex, test_ex = _load_hf_dataset(hf_name, hf_subset, text_col, label_col, shuffle=True, n_train=2800, n_test=1200)
    else:
        valid = ['liar'] + list(_HF_CONFIGS.keys())
        raise ValueError(f"Unknown dataset '{dataset_name}', choose from {valid}.")

    def pack(exs):
        return {"sentences": [e[0] for e in exs], "labels": [e[1] for e in exs]}

    print(f"[{dataset_name}] Train: {len(train_ex)}, Test: {len(test_ex)}")
    return {"train": pack(train_ex), "test": pack(test_ex)}


if __name__ == "__main__":
    for name in ['liar'] + list(_HF_CONFIGS.keys()):
        print(f"\n{'='*40} {name} {'='*40}")
        dt = load_dataset(name)
        print(dt["train"]["sentences"][:5])
        print(dt["train"]["labels"][:5])
