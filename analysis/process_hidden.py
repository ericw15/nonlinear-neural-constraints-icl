import numpy as np
import torch
from tqdm import trange
from analysis.classifiers import make_classifier, is_torch_classifier
from typing import List, Union
from utils import extract_assistant_header


def _mean_pool_span(h_span, dim):
    """Cast to float32, mean-pool over dim, cast back. No-op if already float32."""
    orig_dtype = h_span.dtype
    if orig_dtype != torch.float32:
        return h_span.float().mean(dim=dim).to(orig_dtype)
    return h_span.mean(dim=dim)


def find_last_subseq(tokens, subseq, valid_length):
    """from tokens[-valid_length:] find the last occurrence of subseq"""
    length = len(tokens)
    sub_length = len(subseq)
    for i in range(length - sub_length, length - valid_length - 1, -1):
        if (tokens[i:i + sub_length] == subseq).all():
            return i
    return None


def extract_last_sentence_span(input_ids, valid_length, assistant_ids, end_token_ids):
    last_assistant_ids = find_last_subseq(input_ids, assistant_ids, valid_length)
    if last_assistant_ids is None:
        start = len(input_ids) - valid_length
    else:
        start = last_assistant_ids + len(assistant_ids)

    end = len(input_ids)
    for j in range(start, end):
        if int(input_ids[j].item()) in end_token_ids:
            end = j
            break
    return start, end


def extract_last_representations(hidden, batch_tokens, assistant_tag, eos_tag, method='mean'):
    """Extract the hidden states from last assistant tag to the first eos tag after that"""
    if method == 'mean':
        batch_input_ids = batch_tokens['input_ids'].cpu()
        all_representations = []
        for b in range(batch_input_ids.shape[0]):
            sent_len = int(batch_tokens['attention_mask'][b].sum().item())
            start, end = extract_last_sentence_span(batch_input_ids[b], sent_len, assistant_tag[1], eos_tag[1])
            h_slice = hidden[:, b, start:end, :]
            all_representations.append(_mean_pool_span(h_slice, dim=1).unsqueeze(1))  # (n_layers, 1, hidden_size)
        return torch.cat(all_representations, dim=1)  # (n_layers, batch_size, hidden_size)
    elif method == 'last':
        # Fast path assumes left padding.
        return hidden[:, :, -2, :]  # (n_layers, batch_size, hidden_size), -2 to avoid eos token
    else:
        raise ValueError(f"Unknown method: {method}, must be one of 'mean', 'last'")


@torch.inference_mode()
def get_hiddens(model, tokenizer, data: Union[List[str], str], batch_size=20, method='mean', device=None):
    """Extract hidden states from model for given data
    method determines how to extract the hidden states:
        'mean': average over all tokens from last assistant tag to the first eos tag after that
        'last': use the last token's hidden state
    """
    assert tokenizer.padding_side == 'left', "Tokenizer padding side must be 'left'"
    if isinstance(data, str):
        data = [data]
    hiddens = []

    assistant_tag_name = extract_assistant_header(tokenizer)
    assistant_tag = (assistant_tag_name, tokenizer.encode(assistant_tag_name, add_special_tokens=False, return_tensors="pt")[0])
    eos_tag_name = tokenizer.special_tokens_map['eos_token']
    eos_tag = (eos_tag_name, tokenizer.encode(eos_tag_name, add_special_tokens=False, return_tensors="pt")[0])

    n_layers = model.config.num_hidden_layers
    tokens = tokenizer(data, return_tensors="pt", padding=True).to(model.device)  # (batch_size, seq_len)
    _, seq_len = tokens['input_ids'].shape
    assert seq_len <= model.config.max_position_embeddings, f"Sequence length {seq_len} exceeds model max context length {model.config.max_position_embeddings}"

    for i in trange(0, len(data), batch_size, desc="Extracting hiddens"):
        batch_tokens = {key: value[i:i + batch_size] for key, value in tokens.items()}
        outputs = model(**batch_tokens, output_hidden_states=True)
        batch_hiddens = torch.stack([outputs.hidden_states[j+1] for j in range(n_layers)], dim=0)  # (n_layers, batch_size, seq_len, hidden_size)
        batch_hiddens = extract_last_representations(batch_hiddens, batch_tokens, assistant_tag, eos_tag, method)
        hiddens.append(batch_hiddens.detach() if device is None else batch_hiddens.detach().to(device))

    hiddens = torch.cat(hiddens, dim=1)  # (n_layers, total_batch_size, hidden_size)
    return hiddens


def _to_classifier_input(tensor, clf):
    """Convert hidden tensor to the right format: numpy for sklearn, CUDA tensor for torch.
    Device transfer (CPU→CUDA) is handled internally by the classifier's _ensure_tensor call.
    """
    if is_torch_classifier(clf):
        return tensor.float()
    return tensor.cpu().float().numpy()


def train_classify_hiddens(hiddens, labels, method='lr', normalize=True, pc_number=None):
    """Train classifiers for each layer using hidden states
    :param hiddens: tensor (n_layers, batch_size, hidden_size)
    :param labels: list of labels, [batch_size]
    :param method: str, classifier type, 'lr' or 'pcascore'
    :param normalize: bool, whether to normalize the hidden states
    :param pc_number: int, number of principal components to use
    :return: dict of classifiers, dict of accuracies
    """
    all_classifiers = {}
    all_accuracies = {}

    for layer in trange(hiddens.shape[0], desc="Training classifiers"):
        clf = make_classifier(method, normalize, pc_number)
        value = _to_classifier_input(hiddens[layer], clf)
        clf.fit(value, labels)
        all_classifiers[layer] = clf
        all_accuracies[layer] = clf.score(value, labels)

    return all_classifiers, all_accuracies


def eval_classify_hiddens(hiddens, all_classifiers, return_type='accuracy', labels=None, pc_number=None):
    kwargs = {'pc_number': pc_number} if pc_number is not None else {}

    def _eval_single(layer_hiddens, clf):
        layer_hiddens = _to_classifier_input(layer_hiddens, clf)
        if return_type == 'score':
            return clf.decision_function(layer_hiddens, **kwargs)
        if return_type == 'accuracy':
            preds = clf.predict(layer_hiddens, **kwargs)
            y = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
            return float(np.mean(preds == y))
        raise ValueError(f"Unknown return_type: {return_type}, must be one of 'accuracy', 'score'")

    return {i: _eval_single(hiddens[i], all_classifiers[i]) for i in range(hiddens.shape[0])}
