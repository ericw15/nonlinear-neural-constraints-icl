from abc import ABC, abstractmethod
import numpy as np
import torch
from torch.nn import functional as F

BF_EPS = 1e-4  # bfloat16 numerical-stability floor
EPS = 1e-9
LARGE_BF_NEG = -1e5


def causal_mask(seq: int, device: str) -> torch.Tensor:
    """Lower triangular mask excluding diagonal: mask[i,j] = True if j < i."""
    return torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=device), diagonal=-1)


def not_seen_tensor(device: str, dtype: torch.dtype) -> torch.Tensor:
    """sentinel value for unseen classes; initialized as constant to avoid device mismatch"""
    return torch.tensor(LARGE_BF_NEG, dtype=dtype, device=device)


def pairwise_sq_dist(hiddens, batch_size, dtype, device) -> torch.Tensor:
    """Pairwise squared Euclidean distances [batch, seq, seq], normalized by dim."""
    batch, seq, dim = hiddens.shape
    sq_dists = torch.empty(batch, seq, seq, dtype=dtype, device=device)

    for i in range(0, batch, batch_size):
        end = min(i + batch_size, batch)
        h_chunk = hiddens[i:end].float()
        sq_dists[i:end] = (torch.cdist(h_chunk, h_chunk, p=2).pow(2) / dim).to(dtype)

    return sq_dists


def online_class_averaging(hiddens, labels, n_classes, dtype, device):
    """Compute causal cumulative class-wise sums and counts for online learning.

    For each position t, computes the sum of hidden states and count of examples
    seen before t for each class, enabling causal prototype/Bayesian computation.

    Args:
        hiddens: [batch, seq, hidden_size] hidden state vectors
        labels: [batch, seq] class labels (0-indexed integers)
        n_classes: number of classes

    Returns:
        cum_sums: [batch, seq, n_classes, hidden_size] cumulative sum of hiddens per class
        cum_counts: [batch, seq, n_classes] cumulative count of examples per class
    """
    batch, seq, dim = hiddens.shape
    one_hot = F.one_hot(labels, n_classes).to(dtype)
    weighted = hiddens[:, :, None, :] * one_hot[:, :, :, None]

    cum_sums = torch.cumsum(weighted, dim=1)
    cum_counts = torch.cumsum(one_hot, dim=1)
    # shift: count at t should be sum(0...t-1), use cat to shift: [0, c0, c0+c1, ...]
    cum_sums = torch.cat([torch.zeros(batch, 1, n_classes, dim, dtype=dtype, device=device), cum_sums[:, :-1]], dim=1)
    cum_counts = torch.cat([torch.zeros(batch, 1, n_classes, dtype=dtype, device=device), cum_counts[:, :-1]], dim=1)
    return cum_sums, cum_counts


class CogModel(ABC):
    """Abstract base class for cognitive models of ICL."""

    def __init__(self, dtype: torch.dtype, device: str):
        self.dtype = dtype
        self.device = device

    @abstractmethod
    def forward(self, hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
        """Compute predicted logits [batch, seq, n_classes] using causal context."""
        pass


class Prototype(CogModel):
    """Soft prototype: logit_c = -dist_to_centroid_c²."""

    @torch.no_grad()
    def forward(self, hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
        cum_sums, cum_counts = online_class_averaging(hiddens, labels, n_classes, self.dtype, self.device)
        valid_mask = cum_counts > 0
        centroids = cum_sums / cum_counts.clamp(min=1)[..., None]
        centroids.masked_fill_(~valid_mask[..., None], 0.0)
        sq_dists = ((hiddens[:, :, None, :] - centroids) ** 2).mean(dim=-1)
        return torch.where(valid_mask, -sq_dists, not_seen_tensor(self.device, self.dtype))


class Exemplar(CogModel):
    """Soft exemplar: logit_c = log(sum of similarities to class c examples)."""

    def __init__(self, dtype: torch.dtype, device: str, batch_size: int = 16):
        super().__init__(dtype, device)
        self.batch_size = batch_size

    @torch.no_grad()
    def forward(self, hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
        batch, seq, _ = hiddens.shape
        sq_dists = pairwise_sq_dist(hiddens, self.batch_size, self.dtype, self.device)

        sims = torch.exp(-sq_dists).masked_fill(~causal_mask(seq, self.device), 0.0)
        one_hot = F.one_hot(labels, n_classes)
        cum_counts = torch.cumsum(one_hot, dim=1)
        prior_counts = torch.cat([torch.zeros(batch, 1, n_classes, dtype=cum_counts.dtype, device=self.device), cum_counts[:, :-1]], dim=1)

        class_sims = torch.einsum('bqk,bkc->bqc', sims, one_hot.to(self.dtype))
        unseen_mask = prior_counts == 0
        logits = torch.log(class_sims + BF_EPS)
        return torch.where(unseen_mask, not_seen_tensor(self.device, self.dtype), logits)


class ExemplarAdaptiveSigma(CogModel):
    """Soft exemplar with per-class adaptive bandwidth from online radius estimates."""

    def __init__(self, dtype: torch.dtype, device: str, batch_size: int = 16,
                 min_sigma2: float = 1e-3, default_sigma2: float = 1.0):
        super().__init__(dtype, device)
        self.batch_size = batch_size
        self.min_sigma2 = min_sigma2
        self.default_sigma2 = default_sigma2

    @torch.no_grad()
    def forward(self, hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
        batch, seq, dim = hiddens.shape
        sq_dists = pairwise_sq_dist(hiddens, self.batch_size, self.dtype, self.device)

        mask = causal_mask(seq, self.device)
        one_hot = F.one_hot(labels, n_classes).to(self.dtype)

        cum_sums, cum_counts = online_class_averaging(hiddens, labels, n_classes, self.dtype, self.device)
        cum_sumsq = online_class_sumsq(hiddens, labels, n_classes, self.device)
        counts = cum_counts.float()
        counts_safe = counts.clamp_min(1.0)
        means = cum_sums.float() / counts_safe[..., None]
        mean_norm_sq = (means ** 2).sum(dim=-1)
        second_moment = (cum_sumsq.float() / counts_safe).clamp_min(0.0)
        var = (second_moment - mean_norm_sq).clamp_min(0.0) / dim
        sigma2 = (var + self.min_sigma2).clamp_min(self.min_sigma2)
        sigma2 = torch.where(counts > 0, sigma2, torch.full_like(sigma2, self.default_sigma2))

        logits = torch.zeros(batch, seq, n_classes, dtype=self.dtype, device=self.device)
        ns = not_seen_tensor(self.device, self.dtype)

        for c in range(n_classes):
            sigma2_c = sigma2[:, :, c].clamp_min(EPS)
            scaled = sq_dists.float() / (2.0 * sigma2_c[..., None])
            sims = torch.exp(-scaled).masked_fill(~mask, 0.0)
            class_mask = one_hot[:, :, c].float()
            class_sims = torch.einsum('bqk,bk->bq', sims, class_mask)
            unseen_mask = cum_counts[:, :, c] == 0
            logits[:, :, c] = torch.where(unseen_mask, ns, torch.log(class_sims + BF_EPS).to(self.dtype))

        return logits


class NearestNeighbor(CogModel):
    """Nearest neighbor: logit_c = -min_dist_to_class_c."""

    def __init__(self, dtype: torch.dtype, device: str, batch_size: int = 16):
        super().__init__(dtype, device)
        self.batch_size = batch_size

    @torch.no_grad()
    def forward(self, hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
        batch, seq, _ = hiddens.shape
        sq_dists = pairwise_sq_dist(hiddens, self.batch_size, self.dtype, self.device)

        mask = causal_mask(seq, self.device)
        sq_dists = torch.where(mask, sq_dists, torch.tensor(float('inf'), dtype=self.dtype, device=self.device))

        one_hot = F.one_hot(labels, n_classes).to(torch.bool)
        logits = torch.zeros(batch, seq, n_classes, dtype=self.dtype, device=self.device)
        ns = not_seen_tensor(self.device, self.dtype)

        for c in range(n_classes):
            class_mask = one_hot[:, :, c]
            masked = sq_dists.masked_fill(~class_mask[:, None, :], float('inf'))
            min_dists, _ = masked.min(dim=-1)
            logits[:, :, c] = torch.where(torch.isinf(min_dists), ns, -min_dists)

        return logits


class _SGDFamily(CogModel):
    """Online softmax classifier with a per-family parameter update rule.

    Shared scaffolding handles W/b init, the per-step forward pass, and softmax/CE
    gradient. Subclasses customize only `_step` (and optionally `_init_state`).
    """

    def _init_state(self, batch: int, dim: int, n_classes: int):
        return None

    @abstractmethod
    def _step(self, W: torch.Tensor, b: torch.Tensor, grad_W: torch.Tensor,
              grad: torch.Tensor, state) -> tuple[torch.Tensor, torch.Tensor]:
        """Return updated (W, b) given current params and gradients."""

    @torch.no_grad()
    def forward(self, hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
        batch, seq, dim = hiddens.shape
        logits = torch.zeros(batch, seq, n_classes, dtype=self.dtype, device=self.device)
        W = torch.zeros(batch, dim, n_classes, dtype=self.dtype, device=self.device)
        b = torch.zeros(batch, n_classes, dtype=self.dtype, device=self.device)
        state = self._init_state(batch, dim, n_classes)

        for t in range(seq):
            x = hiddens[:, t, :]
            logit = torch.einsum('bd,bdc->bc', x, W) + b
            logits[:, t, :] = logit

            probs = F.softmax(logit, dim=-1)
            target = F.one_hot(labels[:, t], n_classes).to(self.dtype)
            grad = probs - target
            grad_W = torch.einsum('bd,bc->bdc', x, grad)
            W, b = self._step(W, b, grad_W, grad, state)

        return logits


class OnlineGD(_SGDFamily):
    """Online linear classifier with SGD on cross-entropy loss and decoupled weight decay."""

    def __init__(self, dtype: torch.dtype, device: str, learning_rate: float = 0.1,
                 weight_decay: float = 0.02):
        super().__init__(dtype, device)
        self.lr = learning_rate
        self.wd = weight_decay

    def _step(self, W, b, grad_W, grad, state):
        return (1 - self.wd) * W - self.lr * grad_W, b - self.lr * grad


class AdaGradDiag(_SGDFamily):
    """Online softmax classifier with diagonal AdaGrad preconditioning."""

    def __init__(self, dtype: torch.dtype, device: str, learning_rate: float = 0.3,
                 eps: float = 1e-6):
        super().__init__(dtype, device)
        self.lr = learning_rate
        self.eps = eps

    def _init_state(self, batch, dim, n_classes):
        return {
            'G': torch.zeros(batch, dim, n_classes, dtype=torch.float32, device=self.device),
            'G_b': torch.zeros(batch, n_classes, dtype=torch.float32, device=self.device),
        }

    def _step(self, W, b, grad_W, grad, state):
        state['G'] += grad_W.float().pow(2)
        state['G_b'] += grad.float().pow(2)
        inv_sqrt = torch.rsqrt(state['G'] + self.eps).to(self.dtype)
        inv_sqrt_b = torch.rsqrt(state['G_b'] + self.eps).to(self.dtype)
        return W - self.lr * grad_W * inv_sqrt, b - self.lr * grad * inv_sqrt_b


class OptimalBayesian(CogModel):
    """Bayesian classifier with Gaussian prior on class means.
    we don't use the below *true* Bayesian since in high-dim it approximates the prototype model (likelihood dominates prior)
        ```
        sq_diff = ((hiddens[:, :, None, :] - post_mean) ** 2).sum(dim=-1)
        log_pred = -0.5 * sq_diff / pred_var - 0.5 * dim * torch.log(pred_var)
        ```
    """

    def __init__(self, dtype: torch.dtype, device: str, prior_var: float = 0.5,
                 noise_var: float = 1.0):
        super().__init__(dtype, device)
        self.prior_var = prior_var
        self.noise_var = noise_var

    @torch.no_grad()
    def forward(self, hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
        cum_sums, cum_counts = online_class_averaging(hiddens, labels, n_classes, self.dtype, self.device)
        post_var = 1.0 / (1.0 / self.prior_var + cum_counts / self.noise_var)
        post_mean = post_var[:, :, :, None] * cum_sums / self.noise_var
        pred_var = post_var + self.noise_var

        sq_diff = ((hiddens[:, :, None, :] - post_mean) ** 2).mean(dim=-1)
        log_pred = -0.5 * sq_diff / pred_var - 0.5 * torch.log(pred_var)  # 2*pi is unnecessary

        total_counts = cum_counts.sum(dim=-1, keepdim=True)
        log_prior = torch.log((cum_counts + 1) / (total_counts + n_classes))

        logits = log_pred + log_prior
        logits[:, 0, :] = 0
        return logits


def online_class_sumsq(hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int, device: str) -> torch.Tensor:
    """Causal cumulative sum of squared norms per class."""
    batch, seq, _ = hiddens.shape
    norms = (hiddens.float() ** 2).sum(dim=-1)
    one_hot = F.one_hot(labels, n_classes).float()
    cum_sumsq = torch.cumsum(norms[:, :, None] * one_hot, dim=1)
    return torch.cat([torch.zeros(batch, 1, n_classes, device=device), cum_sumsq[:, :-1]], dim=1)


class StudentTBayesian(CogModel):
    """Bayesian classifier with Student-t predictive distribution (Normal-Inverse-Gamma prior)."""

    def __init__(self, dtype: torch.dtype, device: str, prior_var: float = 1.0,
                 noise_var: float = 1.0, base_df: float = 3.0):
        super().__init__(dtype, device)
        self.prior_var = prior_var
        self.noise_var = noise_var
        self.base_df = base_df

    @torch.no_grad()
    def forward(self, hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
        batch, seq, dim = hiddens.shape

        # Sufficient statistics
        cum_sums, cum_counts = online_class_averaging(hiddens, labels, n_classes, self.dtype, self.device)
        cum_sumsq = online_class_sumsq(hiddens, labels, n_classes, self.device)
        counts = cum_counts.float()
        sums = cum_sums.float()
        sum_sq_norms = cum_sumsq.float()

        # NIG prior params
        kappa0 = max(self.noise_var / self.prior_var, EPS)
        alpha0 = max(self.base_df / 2.0, 1.0001)
        beta0 = self.noise_var * (alpha0 - 1.0)

        # Posterior params
        kappa_n = kappa0 + counts
        alpha_n = alpha0 + 0.5 * counts
        post_mean = sums / kappa_n[..., None].clamp_min(EPS)

        # Posterior scale: scatter + prior-data mean shift
        sum_norm_sq = (sums ** 2).sum(dim=-1)
        counts_safe = counts.clamp_min(1.0)
        scatter = (sum_sq_norms - sum_norm_sq / counts_safe).clamp_min(0.0)
        mean_shift = kappa0 * counts / kappa_n.clamp_min(EPS) * (sum_norm_sq / counts_safe ** 2)
        beta_n = (beta0 + 0.5 * (scatter + mean_shift) / dim).clamp_min(EPS)

        # Predictive Student-t params
        nu = (2.0 * alpha_n).clamp_min(1e-6)
        pred_scale = (beta_n * (kappa_n + 1.0) / (alpha_n * kappa_n).clamp_min(EPS)).clamp_min(EPS)

        # Log-likelihood (normalized by dim for high-dim stability)
        sq_diff = ((hiddens[:, :, None, :].float() - post_mean) ** 2).sum(dim=-1)
        lgamma_diff = torch.lgamma(0.5 * (nu + dim)) - torch.lgamma(0.5 * nu)
        log_norm = lgamma_diff - 0.5 * dim * (torch.log(nu) + np.log(np.pi) + torch.log(pred_scale))
        log_lik = log_norm - 0.5 * (nu + dim) * torch.log1p(sq_diff / (nu * pred_scale))

        # Dirichlet(1) class prior
        log_prior = torch.log((counts + 1.0) / (counts.sum(dim=-1, keepdim=True) + n_classes))

        logits = (log_lik / dim + log_prior).to(hiddens.dtype)
        logits[:, 0, :] = 0
        return logits


class OptimalLinear(CogModel):
    """Recursive least squares (Kalman filter) linear classifier.

    For binary classification, uses a shared covariance matrix P.
    For multi-class (n_classes > 2), uses per-class covariance matrices
    to properly handle the multi-output regression formulation where
    targets are in {-1, +1}^n_classes. This treats each class output
    as an independent regression problem with its own uncertainty estimate.
    """

    def __init__(self, dtype: torch.dtype, device: str, prior_var: float = 1.0,
                 noise_var: float = 0.1):
        super().__init__(dtype, device)
        self.prior_var = prior_var
        self.noise_var = noise_var

    def _init_P(self, batch: int, dim: int, n_classes: int) -> torch.Tensor:
        """Initialize covariance matrix P: full [batch, dim, dim] or per-class [batch, n_classes, dim, dim]."""
        P_base = self.prior_var * torch.eye(dim, dtype=self.dtype, device=self.device)
        if n_classes == 2:
            return P_base.unsqueeze(0).expand(batch, -1, -1).clone()
        return P_base.view(1, 1, dim, dim).expand(batch, n_classes, -1, -1).clone()

    def _compute_Px(self, P: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Compute P @ x for Kalman gain numerator."""
        if P.dim() == 3:  # binary: [batch, dim, dim]
            return torch.einsum('bij,bj->bi', P, x)
        return torch.einsum('bcij,bj->bci', P, x)  # multiclass

    def _compute_K(self, Px: torch.Tensor, x: torch.Tensor, noise_var) -> torch.Tensor:
        """Compute Kalman gain: K = Px / (noise_var + x'Px)."""
        if Px.dim() == 2:  # binary
            xPx = torch.einsum('bi,bi->b', x, Px)
            return Px / (noise_var + xPx)[:, None]
        xPx = torch.einsum('bci,bi->bc', Px, x)
        return Px / (noise_var + xPx)[..., None]

    def _update_P(self, P: torch.Tensor, K: torch.Tensor, Px: torch.Tensor) -> torch.Tensor:
        """Update covariance: P = P - K @ Px'."""
        if P.dim() == 3:  # binary
            return P - torch.einsum('bi,bj->bij', K, Px)
        return P - torch.einsum('bci,bcj->bcij', K, Px)

    def _update_W(self, W: torch.Tensor, K: torch.Tensor, error: torch.Tensor) -> torch.Tensor:
        """Update weights: W = W + K @ error."""
        if K.dim() == 2:  # binary
            return W + torch.einsum('bi,bc->bic', K, error)
        return W + torch.einsum('bci,bc->bic', K, error)

    def _init_extra_state(self, batch: int, dim: int, n_classes: int):
        return None

    def _get_noise_var(self, t: int, x: torch.Tensor, state, labels: torch.Tensor):
        return self.noise_var

    def _update_extra_state(self, state, t: int, x: torch.Tensor, labels: torch.Tensor):
        pass

    @torch.no_grad()
    def forward(self, hiddens: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
        batch, seq, dim = hiddens.shape
        logits = torch.zeros(batch, seq, n_classes, dtype=self.dtype, device=self.device)
        W = torch.zeros(batch, dim, n_classes, dtype=self.dtype, device=self.device)
        P = self._init_P(batch, dim, n_classes)
        state = self._init_extra_state(batch, dim, n_classes)

        for t in range(seq):
            x = hiddens[:, t, :]
            logits[:, t, :] = torch.einsum('bd,bdc->bc', x, W)
            y = 2 * F.one_hot(labels[:, t], n_classes).to(self.dtype) - 1

            noise_var = self._get_noise_var(t, x, state, labels)
            Px = self._compute_Px(P, x)
            K = self._compute_K(Px, x, noise_var)
            W = self._update_W(W, K, y - logits[:, t, :])
            P = self._update_P(P, K, Px)
            self._update_extra_state(state, t, x, labels)

        return logits


class DiagOptimalLinear(OptimalLinear):
    """Diagonal RLS/Kalman filter. O(d) memory approximation."""

    def _init_P(self, batch: int, dim: int, n_classes: int) -> torch.Tensor:
        """Initialize diagonal covariance as vector [batch, dim]."""
        return torch.full((batch, dim), self.prior_var, dtype=self.dtype, device=self.device)

    def _compute_Px(self, P: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Elementwise P * x for diagonal covariance."""
        return P.float() * x.float()

    def _compute_K(self, Px: torch.Tensor, x: torch.Tensor, noise_var) -> torch.Tensor:
        """Kalman gain with diagonal covariance: K = Px / (noise_var + sum(Px * x))."""
        xPx = (Px * x.float()).sum(dim=-1)
        return (Px / (noise_var + xPx)[:, None]).to(self.dtype)

    def _update_P(self, P: torch.Tensor, K: torch.Tensor, Px: torch.Tensor) -> torch.Tensor:
        """Update diagonal covariance: P = P - K * Px."""
        return P - K * Px.to(self.dtype)

    def _update_W(self, W: torch.Tensor, K: torch.Tensor, error: torch.Tensor) -> torch.Tensor:
        """Update weights with diagonal gain: W = W + K[:,:,None] * error[:,None,:]."""
        return W + K[:, :, None] * error[:, None, :]


def online_participation_ratio(v: torch.Tensor) -> torch.Tensor:
    """Participation ratio D = (sum v)^2 / sum v^2, measuring effective dimensionality."""
    sum_v = v.sum(dim=-1)
    sum_v2 = (v ** 2).sum(dim=-1)
    return (sum_v ** 2) / sum_v2.clamp(min=BF_EPS)


def online_snr_estimate(cum_sums: torch.Tensor, cum_counts: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """SNR from class mean separation, clamped to [0.1, 10]."""
    batch, n_classes, dim = cum_sums.shape
    if n_classes < 2:
        return torch.ones(batch, dtype=cum_sums.dtype, device=cum_sums.device)

    counts = cum_counts.clamp(min=1)
    means = cum_sums / counts[..., None]  # [batch, n_classes, dim]
    total_var = v.sum(dim=-1).clamp(min=BF_EPS)

    if n_classes == 2:
        # Binary: single pairwise distance
        dist_sq = ((means[:, 1, :] - means[:, 0, :]) ** 2).sum(dim=-1)
    else:
        # Multiclass: average pairwise distance
        norms_sq = (means ** 2).sum(dim=-1)
        dots = torch.einsum('bcd,bed->bce', means, means)
        pairwise_sq = norms_sq[:, :, None] + norms_sq[:, None, :] - 2 * dots
        mask = torch.triu(torch.ones(n_classes, n_classes, device=cum_sums.device, dtype=torch.bool), diagonal=1)
        dist_sq = pairwise_sq[:, mask].sum(dim=-1) / (n_classes * (n_classes - 1) // 2)

    return (0.5 * dist_sq / total_var).clamp(min=0.1, max=10.0)


class GeometryKalman(DiagOptimalLinear):
    """Diagonal Kalman filter with geometry-adaptive noise variance based on SNR and participation ratio."""

    def __init__(self, dtype: torch.dtype, device: str, prior_var: float = 1.0,
                 base_noise: float = 0.1, gamma: float = 0.1, D_ref: float = 10.0):
        super().__init__(dtype, device, prior_var, base_noise)
        self.gamma = gamma
        self.D_ref = D_ref

    def _init_extra_state(self, batch: int, dim: int, n_classes: int):
        return {
            'v': torch.ones(batch, dim, dtype=self.dtype, device=self.device),
            'cum_sums': torch.zeros(batch, n_classes, dim, dtype=self.dtype, device=self.device),
            'cum_counts': torch.zeros(batch, n_classes, dtype=self.dtype, device=self.device),
        }

    def _get_noise_var(self, t: int, x: torch.Tensor, state, labels: torch.Tensor):
        v = state['v']
        v[:] = (1 - self.gamma) * v + self.gamma * (x ** 2)

        D_t = online_participation_ratio(v)
        SNR_t = online_snr_estimate(state['cum_sums'], state['cum_counts'], v)

        noise_var = self.noise_var / (SNR_t + BF_EPS) * torch.sqrt(D_t / self.D_ref)
        return noise_var.clamp(min=1e-3, max=10.0)

    def _update_extra_state(self, state, t: int, x: torch.Tensor, labels: torch.Tensor):
        n_classes = state['cum_sums'].shape[1]
        one_hot = F.one_hot(labels[:, t], n_classes).to(self.dtype)
        state['cum_sums'] += x[:, None, :] * one_hot[:, :, None]
        state['cum_counts'] += one_hot

    def _update_P(self, P: torch.Tensor, K: torch.Tensor, Px: torch.Tensor) -> torch.Tensor:
        return (P - K * Px.to(self.dtype)).clamp(min=BF_EPS)
