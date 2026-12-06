"""Exact static full-pool, uniform random and highest-EL2N pilot selection."""
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import random
from src.data.splits import stratified_indices
from src.selectors import SelectionResult


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def build_pilot_pool(manifest, count=5000, seed=2026):
    """Select only manifest training records; never load held-out image data."""
    manifest.validate()
    ids = tuple(sorted(manifest.splits['train']))
    lookup = {r.sample_id: r for r in manifest.records}
    labels = [lookup[sid].target for sid in ids]
    chosen = stratified_indices(labels, count=count, seed=seed)
    chosen_ids = tuple(ids[i] for i in chosen)
    chosen_labels = tuple(labels[i] for i in chosen)
    if not chosen_ids:
        raise ValueError('Pilot pool must be nonempty')
    payload = {'sample_ids': chosen_ids, 'labels': chosen_labels,
               'manifest_hash': manifest.manifest_hash, 'dataset': manifest.dataset,
               'version': manifest.version, 'source_split': 'train', 'selection_seed': seed,
               'selection': 'proportional class stratification; deterministic largest-remainder allocation',
               'class_distribution': dict(sorted(Counter(chosen_labels).items()))}
    return {**payload, 'content_hash': content_hash(payload)}


def _validate(request):
    if request.class_constraints:
        raise ValueError('Pilot selectors do not impose class quotas')
    eligible = request.config.get('eligible_ids')
    if eligible is None or set(request.sample_ids) != set(eligible) or len(request.sample_ids) != len(eligible):
        raise ValueError('Selection requires exactly the declared eligible training pool')


def _select(request, method, choose, extra=None):
    _validate(request)
    before = len(request.ledger.records) if request.ledger else 0
    timer = request.ledger.measure('subset_selection') if request.ledger else nullcontext()
    with timer:
        selected = tuple(choose())
        if len(selected) != request.count:
            raise ValueError('Wrong retained count')
        distribution = None
        if request.labels is not None:
            lookup = dict(zip(request.sample_ids, request.labels))
            distribution = dict(sorted(Counter(int(lookup[sid]) for sid in selected).items()))
        result = SelectionResult(selected, metadata={
            'method': method, 'selection_seed': request.seed,
            'pool_ids_hash': content_hash(sorted(request.sample_ids)),
            'selected_ids_hash': content_hash(selected), 'class_distribution': distribution,
            'reuse_policy': 'one static subset shared across target seeds', **(extra or {}),
        }, cost_records=tuple(request.ledger.records[before:]) if request.ledger else ())
        result.validate_pool(request.sample_ids)
    # Capture the completed timer (its record is appended on context exit).
    return SelectionResult(result.sample_ids, metadata=result.metadata,
                           cost_records=tuple(request.ledger.records[before:]) if request.ledger else ())


class FullDatasetSelector:
    def select(self, request):
        if request.count != len(request.sample_ids):
            raise ValueError('Full baseline must retain the entire eligible pilot pool')
        return _select(request, 'full', lambda: sorted(request.sample_ids))


class UniformRandomSelector:
    def select(self, request):
        return _select(request, 'random',
                       lambda: sorted(random.Random(request.seed).sample(sorted(request.sample_ids), request.count)),
                       {'sampling': 'uniform without replacement; no class quotas'})


class HighestScoreSelector:
    def select(self, request):
        if request.scores is None or set(request.scores.sample_ids) != set(request.sample_ids):
            raise ValueError('Scores must exactly cover the eligible pool')
        scores = dict(zip(request.scores.sample_ids, request.scores.scores))
        return _select(request, 'el2n',
                       lambda: sorted(request.sample_ids, key=lambda sid: (-scores[sid], sid))[:request.count],
                       {'tie_break': 'ascending immutable sample ID', 'orientation': 'highest first'})
