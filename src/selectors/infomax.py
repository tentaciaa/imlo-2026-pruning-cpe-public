"""InfoMax paper Eq. (3); explicit local conventions, not upstream reproduction.

See research/methods/INFOMAX.md. Inputs must be aligned training-pool rows.
No target model, labels, held-out samples or device access occurs here.
"""
from time import perf_counter
import numpy as np

PAPER = 'https://arxiv.org/html/2506.01701v1'
UPSTREAM_COMMIT = '15e5fe679dcd5910e4b35aaeeb697bbd8570dad6'


def sparse_similarity(features, neighbors=5, block_size=256):
    """Raw inner-product row top-k, excluding self; deterministic column ties.

    Chunking bounds temporary memory, not the quadratic arithmetic cost.
    Row sparsification is intentionally not silently symmetrized.
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or not features.shape[0] or not features.shape[1]:
        raise ValueError('features must be a nonempty N by D matrix')
    if not np.isfinite(features).all():
        raise ValueError('features must be finite')
    if not isinstance(neighbors, int) or neighbors < 0:
        raise ValueError('neighbors must be a nonnegative integer')
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError('block_size must be positive')
    n = len(features)
    k = min(neighbors, n - 1)
    columns = np.empty((n, k), dtype=np.int64)
    values = np.empty((n, k), dtype=np.float64)
    if not k:
        return columns, values
    for start in range(0, n, block_size):
        stop = min(n, start + block_size)
        block = features[start:stop] @ features.T
        if not np.isfinite(block).all():
            raise ValueError('feature inner products overflowed')
        block[np.arange(stop-start), np.arange(start, stop)] = -np.inf
        # Partition identifies the cutoff; explicitly resolve boundary ties.
        cutoffs = np.partition(block, n-k, axis=1)[:, n-k]
        for local, row in enumerate(block):
            greater = np.flatnonzero(row > cutoffs[local])
            equal = np.flatnonzero(row == cutoffs[local])
            chosen = np.concatenate((greater, equal[:k-len(greater)]))
            chosen = chosen[np.lexsort((chosen, -row[chosen]))]
            columns[start+local] = chosen
            values[start+local] = row[chosen]
    return columns, values


def solve_infomax(importance, columns, values, count, alpha=0.3, iterations=20):
    """Return simplex iterates and final logits from literal paper Eq. (3).

    Uniform initialization is a declared local convention. No convergence or
    objective monotonicity guarantee is asserted. Logits preserve ordering
    even when the numerical softmax probabilities underflow to zero.
    """
    importance = np.asarray(importance, dtype=np.float64)
    columns, values = np.asarray(columns), np.asarray(values, dtype=np.float64)
    n = len(importance)
    if importance.shape != (n,) or not n or not np.isfinite(importance).all():
        raise ValueError('importance must be a nonempty finite vector')
    if columns.ndim != 2 or columns.shape != values.shape or columns.shape[0] != n:
        raise ValueError('invalid sparse graph shapes')
    if columns.dtype.kind not in 'iu' or np.any(columns < 0) or np.any(columns >= n):
        raise ValueError('invalid sparse graph indices')
    if not np.isfinite(values).all():
        raise ValueError('graph weights must be finite')
    if not isinstance(count, (int, np.integer)) or not 0 <= count <= n:
        raise ValueError('count must be an integer within the pool')
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError('alpha must be finite and nonnegative')
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError('iterations must be positive')
    x = np.full(n, 1/n, dtype=np.float64)
    for _ in range(iterations):
        logits = count * (importance - 2 * alpha * np.sum(values*x[columns], axis=1))
        if not np.isfinite(logits).all():
            raise ValueError('solver logits overflowed')
        exp = np.exp(logits-logits.max())
        x = exp / exp.sum()
    return x, logits


def select_infomax(features, importance, count, *, sample_ids=None, alpha=0.3,
                   iterations=20, neighbors=5, partitions=1, seed=2026,
                   block_size=256):
    """Return input-row indices and JSON-safe metadata; uniform training weights.

    Only the no-partition classification setting is implemented. sample_ids
    establish deterministic ties and row-order invariance, not eligibility;
    the caller must validate these against its immutable training manifest.
    """
    begin = perf_counter()
    features, importance = np.asarray(features), np.asarray(importance)
    if features.ndim != 2 or importance.shape != (len(features),):
        raise ValueError('features and importance must have identical row coverage')
    if partitions != 1:
        raise ValueError('only the paper classification setting partitions=1 is supported')
    n = len(features)
    ids = np.asarray(list(range(n)) if sample_ids is None else sample_ids)
    if ids.shape != (n,) or len(set(ids.tolist())) != n:
        raise ValueError('sample_ids must uniquely cover the input rows')
    order = np.argsort(ids, kind='stable')
    columns, values = sparse_similarity(features[order], neighbors, block_size)
    graph_seconds = perf_counter()-begin
    probabilities, logits = solve_infomax(importance[order], columns, values,
                                         count, alpha, iterations)
    ranking = np.argsort(-logits, kind='stable')[:count]
    selected = np.sort(order[ranking])
    binary = np.zeros(n)
    binary[ranking] = 1
    objective = float(importance[order] @ binary - alpha*np.sum(binary[:, None]*values*binary[columns]))
    return selected, {
        'method': 'infomax', 'variant': 'paper-equation supervised local-protocol adaptation',
        'paper': PAPER, 'upstream_commit_reviewed': UPSTREAM_COMMIT,
        'alpha': float(alpha), 'iterations': iterations, 'neighbors': neighbors,
        'effective_neighbors': columns.shape[1], 'partitions': 1,
        'seed': seed, 'randomness': 'none; seed recorded for experiment provenance',
        'similarity': 'raw inner product; directed row top-k; zero diagonal',
        'feature_normalization': 'none', 'score_normalization': 'none',
        'initialization': 'uniform simplex', 'selection': 'top-p final logits (softmax order)',
        'tie_break': 'ascending sample ID', 'training_weights': 'uniform; no reweighting',
        'graph_seconds': graph_seconds, 'selection_seconds': perf_counter()-begin,
        'graph_nonzeros_stored': int(values.size), 'binary_objective': objective,
        'softmax_nonzero_count': int(np.count_nonzero(probabilities)),
        'feature_dimension': features.shape[1], 'block_size': block_size,
        'input_cost_included': False,
        'cost_note': 'Caller must add surrogate training and full training-pool feature/scoring inference.',
    }
