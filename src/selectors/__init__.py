"""Selection contracts, independent of the scoring definition."""
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol
import math
from src.metrics import ScoreResult

@dataclass(frozen=True)
class SelectionRequest:
    sample_ids: tuple[str, ...]
    retained_count: int | None = None
    pruning_ratio: float | None = None
    scores: ScoreResult | None = None
    representations: Any = None
    labels: Any = None
    class_constraints: Mapping[int, int] = field(default_factory=dict)
    seed: int = 0
    config: Mapping[str, Any] = field(default_factory=dict)
    ledger: Any = None

    def __post_init__(self):
        if self.retained_count is not None and type(self.retained_count) is not int:
            raise ValueError('retained_count must be an integer')
        if self.labels is not None and len(self.labels) != len(self.sample_ids):
            raise ValueError('Labels must align with sample IDs')
        if self.class_constraints and self.labels is None:
            raise ValueError('Class constraints require aligned labels')
        if not self.sample_ids or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError('Eligible pool must contain unique IDs')
        if (self.retained_count is None) == (self.pruning_ratio is None):
            raise ValueError('Specify exactly one of retained_count or pruning_ratio')
        if self.pruning_ratio is not None and not 0 <= self.pruning_ratio < 1:
            raise ValueError('pruning_ratio must be in [0, 1)')
        if not 1 <= self.count <= len(self.sample_ids):
            raise ValueError('Retained count outside eligible pool')
        if self.scores is not None:
            self.scores.aligned(self.sample_ids)
        if any(type(v) is not int or v < 0 for v in self.class_constraints.values()) or sum(self.class_constraints.values()) > self.count:
            raise ValueError('Infeasible class constraints')

    @property
    def count(self):
        return self.retained_count if self.retained_count is not None else max(1, math.floor(len(self.sample_ids) * (1 - self.pruning_ratio)))

@dataclass(frozen=True)
class SelectionResult:
    sample_ids: tuple[str, ...]
    weights: tuple[float, ...] | None = None
    probabilities: tuple[float, ...] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    cost_records: tuple[Any, ...] = ()

    def __post_init__(self):
        if not self.sample_ids or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError('Selection requires nonempty unique IDs')
        for name in ('weights', 'probabilities'):
            values = getattr(self, name)
            if values is not None:
                if len(values) != len(self.sample_ids) or any(not math.isfinite(v) or v < 0 for v in values) or sum(values) <= 0:
                    raise ValueError(f'{name} must be aligned, finite, nonnegative and nonzero')

    def validate_pool(self, eligible_ids):
        if not set(self.sample_ids).issubset(set(eligible_ids)):
            raise ValueError('Selection contains IDs outside the eligible training pool')

class SubsetSelector(Protocol):
    def select(self, request: SelectionRequest) -> SelectionResult: ...
