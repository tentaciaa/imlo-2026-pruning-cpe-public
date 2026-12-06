"""Definition 2.3 EL2N: a single-checkpoint, unsquared pilot estimator.

No training or inference is hidden in this reduction. The caller supplies a
separate deterministic sweep from one fixed scorer checkpoint and accounts for
its acquisition, forward workload and I/O independently.

Conformance source: Paul, Ganguli and Dziugaite, NeurIPS 2021, Definition
2.3 (accessed 2026-11-27), linked in ScoreResult metadata. This independent
implementation follows the unsquared definition and original author code,
not the squared EL2N of Kirsch's HLB reproduction. No upstream code is imported.
"""
from contextlib import nullcontext
from src.metrics import ScoreResult


def el2n_scores(probabilities, labels):
    """Return ||p - one_hot(y)||_2, validating probabilities and integer labels."""
    import torch
    p = torch.as_tensor(probabilities)
    y = torch.as_tensor(labels, device=p.device)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] < 2 or not p.is_floating_point():
        raise ValueError('Probabilities require a nonempty floating N by K matrix, K >= 2')
    if y.ndim != 1 or len(y) != len(p) or y.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError('Labels must be aligned integer class indices')
    if not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Probabilities must be finite and within [0, 1]')
    if not torch.allclose(p.sum(dim=1), torch.ones(len(p), device=p.device, dtype=p.dtype), atol=1e-6, rtol=1e-5):
        raise ValueError('Probability rows must sum to one')
    if (y < 0).any() or (y >= p.shape[1]).any():
        raise ValueError('Label outside class range')
    one_hot = torch.nn.functional.one_hot(y.long(), num_classes=p.shape[1]).to(p.dtype)
    return torch.linalg.vector_norm(p - one_hot, ord=2, dim=1)


class EL2NScorer:
    def score(self, context):
        ids = tuple(context.sample_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('Scoring requires nonempty unique immutable IDs')
        eligible = context.config.get('eligible_ids')
        if eligible is None or set(ids) != set(eligible) or len(ids) != len(eligible):
            raise ValueError('Scoring IDs must exactly cover the declared eligible training pool')
        if not context.checkpoint:
            raise ValueError('Scorer checkpoint provenance is required')
        before = len(context.ledger.records) if context.ledger else 0
        timer = context.ledger.measure('metric_computation') if context.ledger else nullcontext()
        with timer:
            values = el2n_scores(context.probabilities, context.labels)
            if len(values) != len(ids):
                raise ValueError('Probability rows must align with sample IDs')
            scores = tuple(values.detach().cpu().tolist())
        return ScoreResult(ids, scores, {
            'method': 'EL2N', 'definition': 'unsquared_l2_probability_minus_one_hot',
            'orientation': 'higher_is_retained', 'scorer_trajectories': 1,
            'estimator': 'single-checkpoint bounded pilot; not original ten-trajectory reproduction',
            'checkpoint': context.checkpoint,
            'source': 'https://proceedings.neurips.cc/paper/2021/file/ac56f8fe9eea3e4a365f29f0f1957c55-Paper.pdf',
            'source_definition': '2.3',
        }, tuple(context.ledger.records[before:]) if context.ledger else ())
