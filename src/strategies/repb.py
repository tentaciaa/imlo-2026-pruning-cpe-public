"""RePB local-window / cumulative-temporal-rescaling adaptation.

Epoch-tail flushing is an explicit deviation from released code;
no extra score pass, historical-score threshold, or instantaneous IPW is used.
"""
from copy import deepcopy
import numpy as np
from src.strategies.infobatch import InfoBatchStrategy


class RePBStrategy(InfoBatchStrategy):
    def __init__(self, sample_ids, num_epochs=30, seed=42, prune_ratio=0.6, window_size=128):
        super().__init__(sample_ids, num_epochs, seed, prune_ratio, delta=1.)
        if type(window_size) is not int or window_size < 1:
            raise ValueError('window_size must be a positive integer')
        self.window_size = window_size
        self.counts = np.zeros(len(self.sample_ids), dtype=np.int64)
        self.pending_indices, self.pending_losses, self.survivors = [], [], []

    def _prune_window(self, indices, values):
        indices = np.asarray(indices, dtype=np.int64)
        values = np.asarray(values, dtype=np.float32)
        easy = np.flatnonzero(values < values.mean())
        hard = np.flatnonzero(values >= values.mean())
        keep = self.rng.choice(easy, int(self.keep_ratio * len(easy)), replace=False)
        self.survivors.extend(indices[np.concatenate((hard, keep))].tolist())

    def observe(self, observation):
        indices, values = self._indices_losses(observation)
        self.scores[indices] = values
        self.seen[indices] = True
        self.pending_indices.extend(indices.tolist())
        self.pending_losses.extend(values.tolist())
        while len(self.pending_indices) >= self.window_size:
            self._prune_window(self.pending_indices[:self.window_size], self.pending_losses[:self.window_size])
            del self.pending_indices[:self.window_size]
            del self.pending_losses[:self.window_size]

    def refresh(self, state):
        if state.epoch == self.epoch:
            return self.selection
        tail_flushed = 0
        if self.selection is None:
            indices = np.arange(max(1, int(self.keep_ratio * len(self.sample_ids))))
            added = 0
        else:
            # Finish this epoch's short window, never mix model states across epochs.
            if self.pending_indices:
                tail_flushed = len(self.pending_indices)
                self._prune_window(self.pending_indices, self.pending_losses)
                self.pending_indices, self.pending_losses = [], []
            inactive = np.flatnonzero(~self.seen)
            # Released code uses N - survivors, NOT number of inactive points.
            added = min(int((len(self.sample_ids) - len(self.survivors)) * self.keep_ratio), len(inactive))
            extra = self.rng.choice(inactive, added, replace=False)
            indices = np.concatenate((np.asarray(self.survivors, dtype=np.int64), extra))
        if not self._begin(state.epoch):
            return self.selection
        self.survivors = []
        self.counts[indices] += 1
        weights = (self.epoch + 1) / self.counts[indices]
        permutation = self.rng.permutation(len(indices))
        return self._result(indices[permutation], weights[permutation],
                            variant='prefix_initialization_fixed_windows_flush_tail', window_size=self.window_size,
                            inactive_added=added, tail_flushed=tail_flushed, full_data_restoration=False)

    def _config(self):
        return super()._config() + (self.window_size,)

    def state_dict(self):
        state = super().state_dict()
        for key in ('counts', 'pending_indices', 'pending_losses', 'survivors'):
            state[key] = deepcopy(getattr(self, key))
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for key in ('counts', 'pending_indices', 'pending_losses', 'survivors'):
            setattr(self, key, deepcopy(state[key]))
