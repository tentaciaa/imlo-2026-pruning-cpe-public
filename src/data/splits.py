"""Deterministic exact-size proportional stratification using source indices."""
from collections import Counter, defaultdict
import random


def class_distribution(labels, indices=None):
    return dict(sorted(Counter(labels[i] for i in (range(len(labels)) if indices is None else indices)).items()))


def stratified_indices(labels, count=None, seed=0, indices=None):
    pool = list(range(len(labels))) if indices is None else list(indices)
    if len(set(pool)) != len(pool) or any(i < 0 or i >= len(labels) for i in pool):
        raise ValueError('indices must be unique valid original indices')
    count = len(pool) if count is None else count
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= len(pool):
        raise ValueError('count must be an integer within the eligible pool')
    if not pool:
        return ()
    groups = defaultdict(list)
    for i in pool:
        groups[labels[i]].append(i)
    classes = sorted(groups)
    quotas = {c: count * len(groups[c]) // len(pool) for c in classes}
    remainders = sorted(classes, key=lambda c: (-(count * len(groups[c]) % len(pool)), c))
    for c in remainders[:count - sum(quotas.values())]:
        quotas[c] += 1
    rng = random.Random(seed)
    chosen = []
    for c in classes:
        candidates = sorted(groups[c])
        rng.shuffle(candidates)
        chosen.extend(candidates[:quotas[c]])
    return tuple(sorted(chosen))


def stratified_split(labels, validation_count, seed=0, selection_validation_count=0):
    """Return disjoint train/tuning_validation/optional selection_validation indices.

    For duplicated data, assign ancestry groups before this operation or validate
    resulting membership through DatasetManifest (which rejects split ancestry).
    """
    if selection_validation_count < 0 or validation_count < 0:
        raise ValueError('split counts must be nonnegative')
    validation = stratified_indices(labels, validation_count, seed)
    remaining = sorted(set(range(len(labels))) - set(validation))
    selection = stratified_indices(labels, selection_validation_count, seed + 1, remaining)
    train = tuple(sorted(set(remaining) - set(selection)))
    result = {'train': train, 'tuning_validation': validation}
    if selection_validation_count:
        result['selection_validation'] = selection
    return result


def cifar100_splits(train_labels, test_labels, seed=0, validation_count=5000, selection_validation_count=0):
    if len(train_labels) != 50000 or len(test_labels) != 10000:
        raise ValueError('CIFAR-100 requires intact official 50,000/10,000 pools')
    result = stratified_split(train_labels, validation_count, seed, selection_validation_count)
    result['test'] = tuple(range(len(test_labels)))
    return result
