"""Independent DUAL Eq. (3–4) and explicitly versioned Beta selection.

Provenance and protocol: research/methods/DUAL.md. CPU reductions only; callers
must supply aligned train-mode, pre-update target probabilities and charge their
acquisition. No shortened trajectory is accepted with the default contract.
"""
import numpy as np
from scipy.special import betaln, xlogy, xlog1py

SOURCE_COMMIT = '4ab525d0a6298db8185733d7f4034f132dcb898a'


def _probabilities(target_probs, expected_epochs):
    p = np.asarray(target_probs, dtype=np.float64)
    if p.ndim != 2 or not p.shape[1] or p.shape[0] != expected_epochs:
        raise ValueError(f'Expected aligned [T,N] probabilities with exactly T={expected_epochs}')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Probabilities must be finite and in [0,1]')
    return p


def _scores(scores):
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or not len(s) or not np.isfinite(s).all() or (s < 0).any():
        raise ValueError('Scores must be a finite nonnegative nonempty vector')
    return s


def _budget(budget, n):
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, (int, np.integer)) or not 0 <= budget <= n:
        raise ValueError('Budget must be an integer in [0,N]')


def dual_scores(target_probs, window_size=10, expected_epochs=30, scale=1.0):
    """Mean over all T-J+1 windows of (1-mean(p))*sample_std(p).

    Default paper scale is 1; official CIFAR implementation multiplies by 10.
    Alternate T/J must be explicit and must be reported as protocol variants.
    """
    p = _probabilities(target_probs, expected_epochs)
    if not isinstance(window_size, (int, np.integer)) or not 2 <= window_size <= len(p):
        raise ValueError('Window size must be integer in [2,T]')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Scale must be finite and positive')
    windows = np.lib.stride_tricks.sliding_window_view(p, window_size, axis=0)
    return ((1-windows.mean(axis=-1))*windows.std(axis=-1, ddof=1)).mean(axis=0)*scale


def select_dual(scores, budget):
    """Return positional indices, largest score first; ties by ascending index."""
    s = _scores(scores)
    _budget(budget, len(s))
    return np.argsort(-s, kind='stable')[:budget]


def dual_beta_probabilities(target_probs, scores, prune_rate, *, c_d,
                            variant='official_code', expected_epochs=30):
    """Return normalized Beta-PDF times DUAL and inspectable parameter metadata.

    official_code: alpha=16-beta, beta=15*(1-anchor)*(1-r**c_d).
    paper: alpha=15-beta, same beta. Both use Appendix C top-10 anchor.
    Degenerate/nonfinite distributions raise, never silently sample uniformly.
    """
    p = _probabilities(target_probs, expected_epochs)
    s = _scores(scores)
    if len(s) != p.shape[1]:
        raise ValueError('Scores and probability columns must align')
    if not np.isfinite(prune_rate) or not 0 <= prune_rate < 1:
        raise ValueError('Prune rate must be in [0,1)')
    if not np.isfinite(c_d) or c_d < 1:
        raise ValueError('c_d must be finite and >=1')
    if variant not in ('official_code', 'paper'):
        raise ValueError('Specify official_code or paper Beta variant')
    mean = p.mean(axis=0)
    anchor_ids = select_dual(s, min(10, len(s)))
    anchor = float(mean[anchor_ids].mean())
    beta = 15*(1-anchor)*(1-prune_rate**c_d)
    alpha = (16 if variant == 'official_code' else 15)-beta
    if alpha <= 0 or beta <= 0:
        raise ValueError('Degenerate Beta parameters; cannot perform faithful sampling')
    with np.errstate(divide='ignore', invalid='ignore'):
        log_weights = xlogy(alpha-1, mean)+xlog1py(beta-1, -mean)-betaln(alpha, beta)+np.log(s)
    if np.isnan(log_weights).any() or np.isposinf(log_weights).any() or not np.isfinite(log_weights).any():
        raise ValueError('Undefined Beta weights; no clipping or uniform fallback is permitted')
    weights = np.exp(log_weights-np.max(log_weights))
    weights /= weights.sum()
    return weights, dict(variant=variant, alpha=float(alpha), beta=float(beta),
                         anchor_mean=anchor, anchor_count=len(anchor_ids), c_d=float(c_d),
                         prune_rate=float(prune_rate), expected_epochs=expected_epochs,
                         score_scale_invariant=True, source_commit=SOURCE_COMMIT)


def select_dual_beta(target_probs, scores, budget, seed, *, c_d,
                     variant='official_code', expected_epochs=30):
    """Sample exact budget without replacement using a local legacy NumPy RNG.

    Return indices only. Call dual_beta_probabilities for distribution metadata.
    """
    s = _scores(scores)
    _budget(budget, len(s))
    # Validate the trajectory even for empty/full selection.
    p = _probabilities(target_probs, expected_epochs)
    if p.shape[1] != len(s):
        raise ValueError('Scores and probability columns must align')
    if budget == 0:
        return np.empty(0, dtype=np.int64)
    if budget == len(s):
        return np.arange(len(s))
    weights, _ = dual_beta_probabilities(p, s, 1-budget/len(s), c_d=c_d,
                                        variant=variant, expected_epochs=expected_epochs)
    if np.count_nonzero(weights) < budget:
        raise ValueError('Fewer positive Beta weights than budget; no fallback permitted')
    return np.random.RandomState(seed).choice(len(s), size=budget, replace=False, p=weights)
