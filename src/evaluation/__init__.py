"""Supervised evaluation and explicitly aligned, paired compute comparisons.

Accuracies are fractions; degradation is percentage points. Absent-class recall
and precision use zero for macro averages; absent-class accuracy is null.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np


def classification_metrics(logits, labels, *, sample_ids=None, subgroups=None):
    z, y = np.asarray(logits, dtype=float), np.asarray(labels)
    if z.ndim != 2 or not len(z) or z.shape[1] < 2 or y.shape != (len(z),):
        raise ValueError('Expected nonempty N-by-C logits and aligned labels')
    if not np.isfinite(z).all() or not np.issubdtype(y.dtype, np.integer) or np.any(y < 0) or np.any(y >= z.shape[1]):
        raise ValueError('Invalid logits or class labels')
    if sample_ids is not None and (len(sample_ids) != len(z) or len(set(sample_ids)) != len(z)):
        raise ValueError('Sample IDs must be unique and aligned')
    c = z.shape[1]
    ranking = np.argsort(-z, axis=1, kind='stable')
    pred = ranking[:, 0]
    cm = np.bincount(c * y + pred, minlength=c*c).reshape(c, c)
    tp, support, predicted = cm.diagonal(), cm.sum(1), cm.sum(0)
    recall = np.divide(tp, support, out=np.zeros(c), where=support != 0)
    precision = np.divide(tp, predicted, out=np.zeros(c), where=predicted != 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(c), where=precision+recall != 0)
    shifted = z - z.max(1, keepdims=True)
    ce = np.log(np.exp(shifted).sum(1)) - shifted[np.arange(len(y)), y]
    result = {'sample_count': len(y), 'top1_accuracy': float(np.mean(pred == y)),
              'top5_accuracy': float(np.mean((ranking[:, :min(5,c)] == y[:,None]).any(1))),
              'top5_k': min(5,c), 'macro_precision': float(precision.mean()),
              'macro_recall': float(recall.mean()), 'macro_f1': float(f1.mean()),
              'macro_f1_observed_union': float(f1[(support + predicted) > 0].mean()),
              'macro_f1_observed_union_scope': 'union of true and predicted classes; sklearn default macro F1',
              'cross_entropy': float(ce.mean()), 'confusion_matrix': cm.tolist(),
              'per_class_accuracy': [float(recall[i]) if support[i] else None for i in range(c)],
              'class_support': support.tolist(), 'per_class_precision': precision.tolist(),
              'per_class_recall': recall.tolist(), 'per_class_f1': f1.tolist(),
              'macro_zero_division': 0, 'macro_class_scope': 'all classifier outputs',
              'tie_policy': 'ascending class index'}
    if subgroups is not None:
        groups = np.asarray(subgroups)
        if groups.shape != y.shape:
            raise ValueError('Subgroups must be aligned')
        result['subgroups'] = {str(g): classification_metrics(z[groups == g], y[groups == g]) for g in np.unique(groups)}
    return result


def check_evaluation_access(split, purpose='development', final_test_authorized=False):
    if split not in {'validation', 'tuning_validation', 'selection_validation', 'test'}:
        raise ValueError('Unknown evaluation split')
    if purpose not in {'development', 'checkpoint_selection', 'tuning', 'selection', 'final_report'}:
        raise ValueError('Unknown evaluation purpose')
    if split == 'test' and (purpose != 'final_report' or not final_test_authorized):
        raise PermissionError('Final test requires explicit authorization and final_report purpose')
    if split == 'selection_validation' and purpose not in {'selection', 'development'}:
        raise ValueError('Selection-validation cannot select checkpoints or tune hyperparameters')


def evaluate_model(model, loader, *, device, split='validation', purpose='development', final_test_authorized=False, ledger=None):
    """Explicit inference entry point; logits retained on CPU, never training graphs.

    Evaluation is uniformly weighted per held-out example, independent of any
    training sample weights. The model stays on the requested execution device;
    its original train/eval mode is restored even when evaluation fails.
    """
    check_evaluation_access(split, purpose, final_test_authorized)
    import torch
    from src.utils.device import resolve_device
    from src.compute import CostLedger
    device = resolve_device(str(device))
    ledger = ledger or CostLedger(device)
    if str(ledger.device) != str(device):
        raise ValueError('Evaluation ledger device differs from execution device')
    was_training = model.training
    logits, labels, ids = [], [], []
    try:
        with ledger.measure('transfer'):
            model.to(device)
        model.eval()
        with ledger.measure('evaluation'), torch.no_grad():
            for batch in loader:
                output = model(batch['image'].to(device))
                logits.append(output.detach().cpu().numpy())
                labels.append(batch['target'].detach().cpu().numpy())
                ids.extend(batch['sample_id'])
                ledger.add_counts(forward_samples=len(output), processed_samples=len(output))
    finally:
        model.train(was_training)
    if not logits:
        raise ValueError('Empty evaluation loader')
    with ledger.measure('metric_computation'):
        result = classification_metrics(np.concatenate(logits), np.concatenate(labels), sample_ids=ids)
    return {**result, 'split': split, 'purpose': purpose, 'cost': ledger.to_dict()}


@dataclass(frozen=True)
class SeedResult:
    seed: int
    accuracy: float
    compute: float
    manifest_hash: str
    evaluation_split: str
    regime: str
    budget: float
    compute_unit: str = 'wall_seconds'
    compute_scope: str = 'standalone_total'
    model_protocol: str = 'default'
    execution_fingerprint: str | None = None
    evaluation_fingerprint: str | None = None
    initialization_seed: int | None = None

    def __post_init__(self):
        if not 0 <= self.accuracy <= 1 or not math.isfinite(self.compute) or self.compute <= 0:
            raise ValueError('Accuracy must be a fraction and compute positive/finite')
        if self.regime not in {'fixed_epochs', 'matched_steps', 'matched_total_compute'}:
            raise ValueError('Unknown comparison regime')
        if not math.isfinite(self.budget) or self.budget <= 0 or not self.manifest_hash:
            raise ValueError('Positive budget and manifest provenance required')


def seed_summary(values):
    a = np.asarray(list(values), dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Nonempty finite seed values required')
    return {'n': len(a), 'mean': float(a.mean()), 'std': float(a.std(ddof=1)) if len(a)>1 else None,
            'min': float(a.min()), 'max': float(a.max()), 'values': a.tolist()}


def paired_comparison(baseline, candidate):
    """Require identical seed sets, data, budget, cost scope, units and model protocol.

    Compute is end-to-end caller-supplied cost including method overhead. The
    fixed budget is the planned regime budget; achieved compute is also reported.
    """
    def index(rows):
        rows = list(rows)
        out = {r.seed: r for r in rows}
        if not rows or len(out) != len(rows):
            raise ValueError('Nonempty unique independent seeds required')
        return out
    a, b = index(baseline), index(candidate)
    if any(not row.evaluation_fingerprint for row in (*a.values(), *b.values())):
        raise ValueError('Paired comparison requires actual evaluation fingerprints')
    if any(not row.execution_fingerprint for row in (*a.values(), *b.values())):
        raise ValueError('Paired comparison requires recorded actual execution fingerprints')
    if a.keys() != b.keys():
        raise ValueError('Paired comparison requires exactly matching seeds')
    keys = ('manifest_hash', 'evaluation_split', 'regime', 'budget', 'compute_unit', 'compute_scope', 'model_protocol', 'execution_fingerprint', 'evaluation_fingerprint')
    rows = []
    reference = next(iter(a.values()))
    for seed in sorted(a):
        left, right = a[seed], b[seed]
        if left.initialization_seed != right.initialization_seed:
            raise ValueError('Paired initialization seeds are not aligned')
        if any(getattr(left,k) != getattr(right,k) or getattr(left,k) != getattr(reference,k) for k in keys):
            raise ValueError('Comparison protocols or compute accounting are not aligned')
        rows.append({'seed': seed, 'accuracy_degradation_pp': 100*(left.accuracy-right.accuracy),
                     'relative_compute_savings': 1-right.compute/left.compute,
                     'baseline_accuracy': left.accuracy, 'candidate_accuracy': right.accuracy,
                     'baseline_compute': left.compute, 'candidate_compute': right.compute})
    return {'protocol': {k: getattr(reference,k) for k in keys}, 'pairs': rows,
            'accuracy_degradation_pp': seed_summary(r['accuracy_degradation_pp'] for r in rows),
            'relative_compute_savings': seed_summary(r['relative_compute_savings'] for r in rows),
            'baseline_accuracy': seed_summary(r['baseline_accuracy'] for r in rows),
            'candidate_accuracy': seed_summary(r['candidate_accuracy'] for r in rows)}


def accuracy_compute_frontier(results):
    """Nondominated same-protocol results (higher accuracy, lower total compute)."""
    results = list(results)
    if not results:
        return []
    fields = ('manifest_hash', 'evaluation_split', 'compute_unit', 'compute_scope', 'model_protocol', 'execution_fingerprint', 'evaluation_fingerprint', 'seed')
    if any(any(getattr(r,k) != getattr(results[0],k) for k in fields) for r in results):
        raise ValueError('Frontier results must have aligned provenance')
    return [asdict(r) for r in results if not any(s.compute <= r.compute and s.accuracy >= r.accuracy and
            (s.compute < r.compute or s.accuracy > r.accuracy) for s in results)]
