"""Independent InfoBatch implementation; explicit 30-epoch schedule adaptation.

See research/methods/DYNAMIC_INFOBATCH_REPB.md for source pins and deviations.
"""
from copy import deepcopy
import math
import numpy as np
from src.selectors import SelectionResult


class InfoBatchStrategy:
    def __init__(self, sample_ids, num_epochs=30, seed=42, prune_ratio=0.5, delta=0.875):
        self.sample_ids = tuple(sample_ids)
        if not self.sample_ids or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError('Expected nonempty unique training IDs')
        if type(num_epochs) is not int or num_epochs < 1 or not 0 <= prune_ratio <= .9 or not 0 <= delta <= 1:
            raise ValueError('Invalid epochs, pruning ratio, or delta')
        self.num_epochs, self.seed = num_epochs, seed
        self.prune_ratio, self.delta = prune_ratio, delta
        self.keep_ratio = 1 - prune_ratio
        self.id_to_index = {sid: i for i, sid in enumerate(self.sample_ids)}
        self.scores = np.full(len(self.sample_ids), 3., dtype=np.float32)
        self.rng = np.random.RandomState(seed)
        self.epoch = -1
        self.selection = None
        self.seen = np.zeros(len(self.sample_ids), dtype=bool)

    def _indices_losses(self, observation):
        if observation.losses is None:
            raise ValueError('Raw per-example loss observations are required')
        values = observation.losses
        if hasattr(values, 'detach'):
            values = values.detach().cpu().numpy()
        values = np.asarray(values, dtype=np.float32)
        indices = np.asarray([self.id_to_index[s] for s in observation.sample_ids], dtype=np.int64)
        if values.shape != indices.shape or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Invalid loss vector')
        if len(set(indices)) != len(indices) or self.seen[indices].any():
            raise ValueError('Repeated sample within an epoch')
        if self.selection is None or not set(observation.sample_ids).issubset(self.selection.sample_ids):
            raise ValueError('Observation outside active selection')
        return indices, values

    def _begin(self, epoch):
        if epoch == self.epoch:
            return False
        if epoch != self.epoch + 1 or not 0 <= epoch < self.num_epochs:
            raise ValueError('Epochs must be refreshed sequentially')
        if self.selection is not None and int(self.seen.sum()) != len(self.selection.sample_ids):
            raise ValueError('Previous epoch was not fully observed')
        self.epoch = epoch
        self.seen[:] = False
        return True

    def _result(self, indices, weights, **metadata):
        self.selection = SelectionResult(
            tuple(self.sample_ids[i] for i in indices), tuple(float(w) for w in weights),
            metadata={'method': type(self).__name__, 'epoch': self.epoch,
                      'prune_ratio_parameter': self.prune_ratio,
                      'retained_count': len(indices), 'pool_size': len(self.sample_ids),
                      'weight_normalization': 'batch_mean', **metadata})
        return self.selection

    def refresh(self, state):
        if not self._begin(state.epoch):
            return self.selection
        weights = np.ones(len(self.sample_ids), dtype=np.float32)
        # Explicit zero-based boundary: epochs [0, floor(delta E)) prune.
        restore = self.epoch >= math.floor(self.delta * self.num_epochs)
        if restore:
            indices = np.arange(len(self.sample_ids))
            easy = np.array([], dtype=np.int64)
        else:
            easy = np.flatnonzero(self.scores < self.scores.mean())
            hard = np.flatnonzero(self.scores >= self.scores.mean())
            selected = self.rng.choice(easy, int(self.keep_ratio * len(easy)), replace=False)
            weights[selected] = 1 / self.keep_ratio
            indices = np.concatenate((hard, selected))
        self.rng.shuffle(indices)
        return self._result(indices, weights[indices], easy_count=len(easy),
                            full_data_restoration=restore, variant='explicit_epoch_boundary')

    def observe(self, observation):
        indices, values = self._indices_losses(observation)
        self.scores[indices] = values
        self.seen[indices] = True

    def _config(self):
        return (type(self).__name__, self.sample_ids, self.num_epochs, self.seed, self.prune_ratio, self.delta)

    def state_dict(self):
        return deepcopy({'config': self._config(), 'scores': self.scores,
                         'rng': self.rng.get_state(), 'epoch': self.epoch,
                         'selection': self.selection, 'seen': self.seen})

    def load_state_dict(self, state):
        if state['config'] != self._config():
            raise ValueError('Strategy checkpoint configuration differs')
        for key in ('scores', 'epoch', 'selection', 'seen'):
            setattr(self, key, deepcopy(state[key]))
        self.rng.set_state(deepcopy(state['rng']))
