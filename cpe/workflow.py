"""Controlled two-candidate evaluator. Importing this module needs no ML framework."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Any, Callable, Iterable, Protocol

from .metrics import decision_metrics, plan_metrics, relative_metrics


def _identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty string identifier")


@dataclass(frozen=True)
class Candidate:
    sample_id: str
    cached_loss: float

    def __post_init__(self):
        _identifier(self.sample_id)
        if isinstance(self.cached_loss, bool) or not isinstance(self.cached_loss, (int, float)) or not isfinite(self.cached_loss):
            raise ValueError("Expected a finite cached loss")


def last_observed_loss(candidates: tuple[Candidate, Candidate]) -> str:
    """Select the lowest cached loss, resolving ties by the entire immutable ID."""
    return min(candidates, key=lambda c: (c.cached_loss, c.sample_id)).sample_id


@dataclass(frozen=True)
class Sample:
    """An immutable input reference. Each key fixes the transform for its original slot."""
    sample_id: str
    augmentation_key: str

    def __post_init__(self):
        _identifier(self.sample_id)
        _identifier(self.augmentation_key)


Batch = tuple[Sample, ...]
BRANCHES = ("full", "omit_A", "omit_B")


@dataclass(frozen=True)
class DecisionSpec:
    decision_id: str
    candidates: tuple[Candidate, Candidate]
    context: Batch
    action: Batch
    continuation: tuple[Batch, ...]
    validation: Batch
    branch_order: tuple[str, ...] = BRANCHES

    def __post_init__(self):
        _identifier(self.decision_id)
        if not isinstance(self.candidates, tuple) or len(self.candidates) != 2 or not all(isinstance(c, Candidate) for c in self.candidates):
            raise ValueError("Expected a tuple of two candidates in A, B order")
        if not isinstance(self.continuation, tuple):
            raise ValueError("Continuation must be a tuple of batches")
        if not isinstance(self.branch_order, tuple) or sorted(self.branch_order) != sorted(BRANCHES):
            raise ValueError("Branch order must permute full, omit_A and omit_B")
        for batch in (self.context, self.action, *self.continuation, self.validation):
            if not isinstance(batch, tuple) or not batch or not all(isinstance(s, Sample) for s in batch):
                raise ValueError("Expected a nonempty tuple of Sample references")
            if len({s.sample_id for s in batch}) != len(batch):
                raise ValueError("Duplicate sample in batch")
        ids = {c.sample_id for c in self.candidates}
        if len(ids) != 2 or not ids.issubset(s.sample_id for s in self.action):
            raise ValueError("Action batch must contain both distinct candidates")
        if ids.intersection(s.sample_id for s in self.context):
            raise ValueError("Shared context contains a candidate")
        training_ids = {s.sample_id for batch in (self.context, self.action, *self.continuation) for s in batch}
        if training_ids.intersection(s.sample_id for s in self.validation):
            raise ValueError("Validation IDs overlap training IDs")


class Backend(Protocol):
    """Callbacks run synchronously from the caller's perspective at timing boundaries."""

    def restore(self, state: Any) -> None:
        """Restore a complete state without mutating the supplied state."""
        ...

    def snapshot(self) -> Any:
        """Return a detached, independent checkpoint at a completed update boundary."""
        ...

    def update(self, batch: Batch) -> None:
        """Resolve fixed inputs, take exactly one optimizer step on their mean loss."""
        ...

    def validate(self, batch: Batch) -> float:
        """Evaluate the entire fixed subset in evaluation mode and return its mean CE."""
        ...

    def synchronize(self) -> None:
        """Wait for all pending backend operations. CPU backends may return immediately."""
        ...


def run_decision(spec: DecisionSpec, checkpoint: Any, backend: Backend,
                 rule: Callable[[tuple[Candidate, Candidate]], str] = last_observed_loss,
                 *, metrics: Iterable[str] | None = None) -> dict:
    """Plan from metric names and leave the backend at the last executed branch."""
    plan = plan_metrics(metrics, spec.branch_order)

    def timed(fn, *args):
        backend.synchronize()
        start = perf_counter()
        result = fn(*args)
        backend.synchronize()
        return result, perf_counter() - start

    backend.synchronize()
    start = perf_counter()
    selected_id, selection_seconds = timed(rule, spec.candidates)
    a, b = spec.candidates
    if selected_id not in (a.sample_id, b.sample_id):
        raise ValueError("Rule returned an unknown candidate ID")
    selected = "A" if selected_id == a.sample_id else "B"
    _, source_seconds = timed(backend.restore, checkpoint)
    _, context_seconds = timed(backend.update, spec.context)
    branch_point, snapshot_seconds = timed(backend.snapshot)
    omitted = {"full": None, "omit_A": a.sample_id, "omit_B": b.sample_id}
    branches = {}
    for name in plan["planned_branches"]:
        _, restore_seconds = timed(backend.restore, branch_point)
        action = tuple(s for s in spec.action if s.sample_id != omitted[name])
        batches = (action, *spec.continuation)

        def execute():
            for batch in batches:
                backend.update(batch)

        _, execution_seconds = timed(execute)
        ce, validation_seconds = timed(backend.validate, spec.validation)
        if isinstance(ce, bool) or not isinstance(ce, (int, float)) or not isfinite(ce) or ce < 0:
            raise ValueError("Backend must return finite nonnegative mean validation CE")
        branches[name] = dict(mean_ce=ce, restore_seconds=restore_seconds,
                              execution_seconds=execution_seconds, validation_seconds=validation_seconds,
                              optimizer_updates=len(batches), processed_samples=sum(map(len, batches)),
                              validation_samples=len(spec.validation))
    endpoints = (branches["omit_A"]["mean_ce"], branches["omit_B"]["mean_ce"])
    if "full" in branches:
        values, metric_seconds = timed(decision_metrics, selected, branches["full"]["mean_ce"], *endpoints)
    else:
        values, metric_seconds = timed(relative_metrics, selected, *endpoints)
    costs = dict(selection_seconds=selection_seconds, source_restore_seconds=source_seconds,
                 context_seconds=context_seconds, snapshot_seconds=snapshot_seconds,
                 metric_seconds=metric_seconds, optimizer_updates=1, processed_samples=len(spec.context),
                 validation_samples=0)
    for key in ("optimizer_updates", "processed_samples", "validation_samples"):
        costs[key] += sum(branch[key] for branch in branches.values())
    costs["total_seconds"] = perf_counter() - start
    return dict(decision_id=spec.decision_id, selected_id=selected_id, selected=selected,
                A_id=a.sample_id, B_id=b.sample_id, scientific_horizon=2 + len(spec.continuation),
                plan=plan, executed_branches=list(branches), branches=branches, costs=costs, **values)
