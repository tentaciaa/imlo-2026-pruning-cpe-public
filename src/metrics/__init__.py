"""Sample-scoring contracts; no academic scoring method is implemented."""
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol
import math

@dataclass(frozen=True)
class ScoringContext:
    sample_ids: tuple[str, ...]
    checkpoint: Any = None
    probabilities: Any = None
    labels: Any = None
    losses: Any = None
    embeddings: Any = None
    gradients: Any = None
    histories: Mapping[str, Any] = field(default_factory=dict)
    selection_validation: Any = None
    config: Mapping[str, Any] = field(default_factory=dict)
    ledger: Any = None

@dataclass(frozen=True)
class ScoreResult:
    sample_ids: tuple[str, ...]
    scores: tuple[float, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    cost_records: tuple[Any, ...] = ()

    def __post_init__(self):
        if len(self.sample_ids) != len(self.scores) or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError('Scores require unique, aligned sample IDs')
        if not all(math.isfinite(v) for v in self.scores):
            raise ValueError('Scores must be finite')

    def aligned(self, sample_ids):
        """Explicit ID join; positional alignment is never assumed."""
        lookup = dict(zip(self.sample_ids, self.scores))
        ids = tuple(sample_ids)
        if len(set(ids)) != len(ids):
            raise ValueError('Requested IDs must be unique')
        return tuple(lookup[sid] for sid in ids)

class SampleScorer(Protocol):
    def score(self, context: ScoringContext) -> ScoreResult: ...
