import numpy as np
import torch
from joblib import load
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression as OrigLogisticRegression
from utils import safe_dump

DEFAULT_C = 0.5
DEFAULT_MAX_ITER = 1000


class PCAScorer(BaseEstimator, ClassifierMixin):
    def __init__(self, pc_number, normalize=True):
        self.normalize = normalize
        self.pca_mean = None
        self.components_ = None
        self.threshold_ = 0
        self.score_std_list = None
        self.pc_number = pc_number

    @property
    def axis_(self):
        return self.components_[self.pc_number - 1]

    @property
    def score_std_(self):
        return self.score_std_list[self.pc_number - 1] if self.normalize else 1.0

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.pca_mean = np.mean(X, axis=0)
        X = X - self.pca_mean
        pca = PCA(n_components=min(X.shape[0], X.shape[1]) - 1)
        pca.fit(X)
        self.components_ = pca.components_
        self.score_std_list = np.maximum(np.sqrt(pca.explained_variance_ * (X.shape[0] - 1) / X.shape[0]), 1e-8)
        return self

    def decision_function(self, X, pc_number=None):
        check_is_fitted(self, ['components_', 'score_std_list'])
        X = check_array(X)
        pc = self.pc_number if pc_number is None else pc_number
        axis = self.components_[pc - 1]
        score_std = self.score_std_list[pc - 1] if self.normalize else 1.0
        return (np.dot(X - self.pca_mean, axis) - self.threshold_) / score_std

    def predict(self, X, pc_number=None):
        return (self.decision_function(X, pc_number=pc_number) > 0).astype(int)


class LogisticRegression(OrigLogisticRegression):
    """LogisticRegression wrapper that rescales decision_function by
    the std of the training decision scores.
    """

    def __init__(self, normalize=True, C=DEFAULT_C, max_iter=DEFAULT_MAX_ITER):
        self.normalize = normalize
        super().__init__(C=C, solver='lbfgs', max_iter=max_iter)
        self.score_std_ = None
        self.axis_ = None

    def fit(self, X, y, **kwargs):
        super().fit(X, y)
        train_scores = super().decision_function(X)
        self.score_std_ = max(np.std(train_scores), 1e-8) if self.normalize else 1.0
        self.axis_ = self.coef_.flatten()
        return self

    def decision_function(self, X):
        scores = super().decision_function(X)
        return scores / self.score_std_

    def predict_proba(self, X):
        scores = super().decision_function(X)  # raw, unscaled
        p1 = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1 - p1, p1])


def _torch_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _ensure_tensor(X, device=None):
    """Convert numpy array or CPU tensor to float32 tensor on the default device."""
    if device is None:
        device = _torch_device()
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X)
    return X.float().to(device)


class _TorchClassifierMixin:
    """Shared interface for TorchLogisticRegression and TorchPCAScorer."""

    @property
    def classes_(self):
        return np.array([0, 1])

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)

    def score(self, X, y):
        preds = self.predict(X)
        if isinstance(y, torch.Tensor):
            y = y.cpu().numpy()
        return np.mean(preds == np.asarray(y))


class TorchLogisticRegression(_TorchClassifierMixin):
    """LBFGS logistic regression on CUDA, matching sklearn LogisticRegression wrapper interface.

    Trains with binary_cross_entropy_with_logits + L2 regularization.
    decision_function returns scores normalized by training-set std.
    """

    def __init__(self, normalize=True, C=DEFAULT_C, max_iter=DEFAULT_MAX_ITER):
        self.normalize = normalize
        self.C = C
        self.max_iter = max_iter
        self.weight = None  # (hidden_size,) CUDA tensor
        self.bias = None    # scalar CUDA tensor
        self.axis_ = None   # same as weight
        self.score_std_ = None

    def fit(self, X, y):
        # X: (n, d) tensor or numpy, y: (n,) array-like
        device = _torch_device()
        X = _ensure_tensor(X, device)
        if not isinstance(y, torch.Tensor):
            y = torch.tensor(y, dtype=torch.float32, device=device)
        else:
            y = y.float().to(device)
        n, d = X.shape

        w = torch.zeros(d, device=device, requires_grad=True)
        b = torch.zeros(1, device=device, requires_grad=True)
        reg = 1.0 / self.C

        optimizer = torch.optim.LBFGS([w, b], max_iter=self.max_iter, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad()
            logits = X @ w + b  # (n,)
            loss = F.binary_cross_entropy_with_logits(logits, y, reduction='mean')
            loss = loss + 0.5 * reg * (w @ w) / n
            loss.backward()
            return loss

        optimizer.step(closure)

        self.weight = w.detach()
        self.bias = b.detach().squeeze()
        self.axis_ = self.weight

        # normalize by training score std
        with torch.no_grad():
            train_scores = X @ self.weight + self.bias
            self.score_std_ = max(train_scores.std().item(), 1e-8) if self.normalize else 1.0
        return self

    @torch.no_grad()
    def decision_function(self, X):
        X = _ensure_tensor(X, self.weight.device)
        scores = (X @ self.weight + self.bias) / self.score_std_
        return scores.cpu().numpy()

    @property
    def coef_(self):
        return self.weight.detach().cpu().numpy().reshape(1, -1)

    @torch.no_grad()
    def predict_proba(self, X):
        X = _ensure_tensor(X, self.weight.device)
        logits = X @ self.weight + self.bias  # raw logits, not std-normalized
        p1 = torch.sigmoid(logits).cpu().numpy()
        return np.column_stack([1 - p1, p1])

    def state_dict(self):
        return {'weight': self.weight.cpu(), 'bias': self.bias.cpu(),
                'score_std_': self.score_std_, 'normalize': self.normalize, 'C': self.C}

    @classmethod
    def from_state_dict(cls, sd):
        obj = cls(normalize=sd['normalize'], C=sd['C'])
        device = _torch_device()
        obj.weight = sd['weight'].to(device)
        obj.bias = sd['bias'].to(device)
        obj.axis_ = obj.weight
        obj.score_std_ = sd['score_std_']
        return obj


class TorchPCAScorer(_TorchClassifierMixin):
    """PCA scorer on CUDA via torch.linalg.svd, matching sklearn PCAScorer interface."""

    def __init__(self, pc_number, normalize=True):
        self.normalize = normalize
        self.pc_number = pc_number
        self.pca_mean = None       # (d,) CUDA tensor
        self.components_ = None    # (k, d) CUDA tensor
        self.threshold_ = 0
        self.score_std_list = None  # (k,) CUDA tensor

    @property
    def axis_(self):
        return self.components_[self.pc_number - 1]

    @property
    def score_std_(self):
        return self.score_std_list[self.pc_number - 1].item() if self.normalize else 1.0

    @torch.no_grad()
    def fit(self, X, y=None):
        device = _torch_device()
        X = _ensure_tensor(X, device)
        n, d = X.shape
        self.pca_mean = X.mean(dim=0)
        X_centered = X - self.pca_mean
        # economy SVD: X_centered = U @ diag(S) @ Vt
        k = min(n, d) - 1
        U, S, Vt = torch.linalg.svd(X_centered, full_matrices=False)
        self.components_ = Vt[:k]  # (k, d)
        # explained_variance = S^2 / n, score_std = sqrt(explained_variance * (n-1)/n) = S * sqrt((n-1)/n) / sqrt(n)
        # but matching sklearn: explained_variance_ = S^2/(n-1), score_std = sqrt(explained_variance_ * (n-1)/n) = S/sqrt(n)
        self.score_std_list = torch.clamp(S[:k] / (n ** 0.5), min=1e-8)
        return self

    @torch.no_grad()
    def decision_function(self, X, pc_number=None):
        X = _ensure_tensor(X, self.pca_mean.device)
        pc = self.pc_number if pc_number is None else pc_number
        axis = self.components_[pc - 1]
        score_std = self.score_std_list[pc - 1].item() if self.normalize else 1.0
        scores = ((X - self.pca_mean) @ axis - self.threshold_) / score_std
        return scores.cpu().numpy()

    def predict(self, X, pc_number=None):
        return (self.decision_function(X, pc_number=pc_number) > 0).astype(int)

    def predict_proba(self, X):
        scores = self.decision_function(X)  # already numpy
        p1 = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1 - p1, p1])

    def state_dict(self):
        return {'pca_mean': self.pca_mean.cpu(), 'components_': self.components_.cpu(),
                'score_std_list': self.score_std_list.cpu(), 'threshold_': self.threshold_,
                'normalize': self.normalize, 'pc_number': self.pc_number}

    @classmethod
    def from_state_dict(cls, sd):
        obj = cls(pc_number=sd['pc_number'], normalize=sd['normalize'])
        device = _torch_device()
        obj.pca_mean = sd['pca_mean'].to(device)
        obj.components_ = sd['components_'].to(device)
        obj.score_std_list = sd['score_std_list'].to(device)
        obj.threshold_ = sd['threshold_']
        return obj


def make_classifier(method, normalize=True, pc_number=None):
    """Auto-select PyTorch CUDA or sklearn classifier based on GPU availability."""
    use_cuda = torch.cuda.is_available()
    if method == 'lr':
        return TorchLogisticRegression(normalize) if use_cuda else LogisticRegression(normalize)
    elif method == 'pcascore':
        return TorchPCAScorer(pc_number, normalize) if use_cuda else PCAScorer(pc_number, normalize)
    raise ValueError(f"Unknown method: {method}, must be one of 'lr', 'pcascore'")


def is_torch_classifier(clf):
    return isinstance(clf, (TorchLogisticRegression, TorchPCAScorer))


def save_classifiers(clf_dict, path):
    """Save a dict of torch classifiers via torch.save."""
    sd = {k: v.state_dict() for k, v in clf_dict.items()}
    # tag with class name so we can reconstruct on load
    meta = {k: type(v).__name__ for k, v in clf_dict.items()}
    torch.save({'state_dicts': sd, 'meta': meta}, path)


def load_classifiers(path):
    """Load torch classifiers saved by save_classifiers."""
    data = torch.load(path, weights_only=False)
    cls_map = {'TorchLogisticRegression': TorchLogisticRegression,
               'TorchPCAScorer': TorchPCAScorer}
    return {k: cls_map[data['meta'][k]].from_state_dict(v) for k, v in data['state_dicts'].items()}


def save_clf_dispatch(all_classifiers, path):
    """Save classifiers: torch.save for CUDA classifiers, safe_dump for sklearn."""
    sample = next(iter(all_classifiers.values()))
    if is_torch_classifier(sample):
        save_classifiers(all_classifiers, path)
    else:
        safe_dump(all_classifiers, path)


def load_clf_dispatch(path):
    """Load classifiers, dispatching by file format.

    torch.save writes a ZIP archive (magic 'PK\\x03\\x04'); joblib uses a
    compression header. Sniff the first 4 bytes so real torch errors
    (e.g. CUDA OOM) surface instead of silently falling through to joblib.
    """
    with open(path, 'rb') as f:
        is_torch = f.read(4) == b'PK\x03\x04'
    return load_classifiers(path) if is_torch else load(path)
