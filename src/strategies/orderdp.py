"""Independent, single-process adaptation of OrderDP's official CIFAR policy.

See research/methods/ORDERDP.md for provenance and explicit integration differences.
"""
import math
import numpy as np
import torch
from src.selectors import SelectionResult


def orderdp_indices(scores, candidate_count, retained_count, seed):
    """Uniform candidates, top cached losses, then shuffle (official CPU rule)."""
    scores = torch.as_tensor(scores, device='cpu', dtype=torch.float32)
    if scores.ndim != 1 or not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Scores must be finite, nonnegative and one-dimensional')
    if not 1 <= retained_count <= candidate_count <= len(scores):
        raise ValueError('Require 1 <= retained_count <= candidate_count <= N')
    rng = np.random.RandomState(seed)
    candidates = rng.choice(len(scores), candidate_count, replace=False)
    if retained_count < candidate_count:
        positions = torch.topk(scores[candidates], retained_count, sorted=False).indices.numpy()
        selected = candidates[positions]
    else:
        selected = candidates.copy()
    rng.shuffle(selected)
    return selected


def rank_inclusion_probability(n, s, q, rank):
    """Exact probability for a strict descending score rank, for small diagnostics.

    This is NOT an inverse-probability weight and is not used by training. Tied
    scores do not define a strict rank; torch.topk ties are backend dependent.
    """
    if not 1 <= q <= s <= n or not 1 <= rank <= n:
        raise ValueError('Invalid population, candidate, retained count or rank')
    return sum(math.comb(rank - 1, higher) * math.comb(n - rank, s - 1 - higher)
               for higher in range(max(0, s - 1 - (n - rank)), min(q - 1, rank - 1) + 1)) / math.comb(n, s)


class OrderDPStrategy:
    """Epoch-level cached training-loss policy; no warmup or full-data tail."""
    def __init__(self, sample_ids, random_len_ratio=0.8, top_q_ratio=0.625, seed=0):
        self.sample_ids = tuple(sample_ids)
        if not self.sample_ids or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError('Training sample IDs must be nonempty and unique')
        if not 0 < random_len_ratio <= 1 or not 0 < top_q_ratio <= 1:
            raise ValueError('Both ratios must lie in (0, 1]')
        if type(seed) is not int or not 0 <= seed < 2**32 - 1:
            raise ValueError('Seed must be a nonnegative 32-bit integer')
        self.random_len_ratio = float(random_len_ratio)
        self.top_q_ratio = float(top_q_ratio)
        self.seed = seed
        self.candidate_count = int(random_len_ratio * len(self.sample_ids))
        self.retained_count = int(top_q_ratio * self.candidate_count)
        if self.retained_count < 1:
            raise ValueError('Ratios round to an empty retained set')
        self.scores = torch.full((len(self.sample_ids),), 3.0, dtype=torch.float32)
        self._positions = {sid: i for i, sid in enumerate(self.sample_ids)}
        self.selection = None
        self._active_ids = set()
        self.epoch = None

    def refresh(self, state):
        epoch = state.epoch
        if type(epoch) is not int or epoch < 0:
            raise ValueError('Epoch must be a nonnegative integer')
        if epoch == self.epoch:
            return self.selection
        indices = orderdp_indices(self.scores, self.candidate_count, self.retained_count,
                                  (self.seed + epoch + 1) % 2**32)
        self.selection = SelectionResult(tuple(self.sample_ids[i] for i in indices), metadata={
            'method': 'orderdp', 'candidate_count': self.candidate_count,
            'retained_count': self.retained_count, 'epoch': epoch,
            'loss_normalization': 'batch_mean', 'initial_score': 3.0,
            'policy': 'official_cifar_cached_loss', 'calibration_passes': 0,
            'full_data_tail': False, 'tie_policy': 'torch_cpu_topk_sorted_false',
        })
        self._active_ids = set(self.selection.sample_ids)
        self.epoch = epoch
        return self.selection

    def observe(self, observation):
        ids = tuple(observation.sample_ids)
        if self.selection is None or not set(ids).issubset(self._active_ids):
            raise ValueError('Observations must belong to the active training selection')
        if not ids or len(set(ids)) != len(ids) or observation.losses is None:
            raise ValueError('Unique observed IDs and per-sample losses are required')
        losses = torch.as_tensor(observation.losses).detach().to(device='cpu', dtype=torch.float32)
        if losses.shape != (len(ids),) or not torch.isfinite(losses).all() or (losses < 0).any():
            raise ValueError('Observed losses must be aligned, finite and nonnegative')
        self.scores[[self._positions[sid] for sid in ids]] = losses

    def state_dict(self):
        return {'sample_ids': self.sample_ids, 'random_len_ratio': self.random_len_ratio,
                'top_q_ratio': self.top_q_ratio, 'seed': self.seed,
                'scores': self.scores.clone(), 'selection': self.selection, 'epoch': self.epoch}

    def load_state_dict(self, state):
        for field in ('sample_ids', 'random_len_ratio', 'top_q_ratio', 'seed'):
            if state[field] != getattr(self, field):
                raise ValueError(f'OrderDP checkpoint mismatch: {field}')
        scores = torch.as_tensor(state['scores']).detach().cpu().float().clone()
        if scores.shape != self.scores.shape or not torch.isfinite(scores).all() or (scores < 0).any():
            raise ValueError('Invalid checkpoint scores')
        selection = state['selection']
        if selection is not None:
            selection.validate_pool(self.sample_ids)
            if len(selection.sample_ids) != self.retained_count:
                raise ValueError('Invalid checkpoint retained count')
        self.scores, self.selection, self.epoch = scores, selection, state['epoch']
        self._active_ids = set(selection.sample_ids) if selection is not None else set()
