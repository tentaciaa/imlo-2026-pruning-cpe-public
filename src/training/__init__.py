"""Shared opt-in training engine, observations, budgets and trusted checkpoints.

Interrupted execution retains the last committed checkpoint; incomplete steps and
epoch transitions are replayed on resume. Log consumers must discard records newer
than checkpoint step/epoch counters (external hooks must be replay-safe).
Exact mid-epoch resume requires deterministic epoch loader factories, num_workers=0,
no persistent workers, and checkpointable strategies. Checkpoints use pickle and
must only be loaded from trusted experiment output. Budgets stop between steps;
a single atomic step can exceed a wall-time/estimated-FLOP limit.
Validation budgets are checked between batches; incomplete validation is discarded.
"""
from dataclasses import dataclass, asdict, field
from pathlib import Path
import math
import os
import random
import time
from typing import Any

@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int | None = 1
    max_steps: int | None = None
    max_wall_seconds: float | None = None
    max_compute_seconds: float | None = None
    max_estimated_flops: float | None = None
    estimated_flops_per_sample: float | None = None
    precision: str = 'float32'
    weight_normalization: str = 'batch_mean'
    early_stopping_patience: int | None = None
    min_delta: float = 0.0
    checkpoint_path: str | None = None
    checkpoint_every_steps: int | None = None
    scheduler_interval: str = 'epoch'

    def __post_init__(self):
        for name in ('max_epochs', 'max_steps', 'max_wall_seconds', 'max_compute_seconds', 'max_estimated_flops', 'estimated_flops_per_sample', 'checkpoint_every_steps'):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be positive and finite')
        if self.max_estimated_flops is not None and self.estimated_flops_per_sample is None:
            raise ValueError('FLOP budget requires a declared analytical per-sample estimate')
        for name in ('max_epochs', 'max_steps', 'checkpoint_every_steps', 'early_stopping_patience'):
            if getattr(self, name) is not None and type(getattr(self, name)) is not int:
                raise ValueError(f'{name} must be an integer')
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError('min_delta must be finite and nonnegative')
        if self.max_epochs is None and self.max_steps is None and self.max_wall_seconds is None and self.max_compute_seconds is None and self.max_estimated_flops is None:
            raise ValueError('At least one stopping budget is required')
        if self.precision not in ('float32', 'bfloat16', 'float16'):
            raise ValueError('Supported precision: float32, bfloat16, float16 (CUDA only)')
        if self.weight_normalization not in ('batch_mean', 'weight_sum'):
            raise ValueError('Unknown weight normalization')
        if self.scheduler_interval not in ('step', 'epoch', 'validation'):
            raise ValueError('Unknown scheduler interval')
        if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
            raise ValueError('Patience must be >=1')

@dataclass
class TrainingState:
    epoch: int = 0
    batch_in_epoch: int = 0
    optimizer_steps: int = 0
    consumed_batches: int = 0
    skipped_optimizer_steps: int = 0
    processed_samples: int = 0
    wall_seconds: float = 0.0
    estimated_flops: float | None = None
    best_validation_loss: float = float('inf')
    bad_epochs: int = 0
    stop_reason: str | None = None
    history: list = field(default_factory=list)

@dataclass(frozen=True)
class ObservationRequest:
    losses: bool = False
    logits: bool = False
    probabilities: bool = False
    embeddings: bool = False
    gradients: bool = False

@dataclass
class StepObservation:
    sample_ids: tuple[str, ...]
    step: int
    mean_loss: float
    losses: Any = None
    logits: Any = None
    probabilities: Any = None
    embeddings: Any = None
    gradients: Any = None


def weighted_loss(losses, weights=None, normalization='batch_mean'):
    """batch_mean preserves inverse-probability estimators; weight_sum is explicit."""
    import torch
    if losses.ndim != 1 or losses.numel() == 0:
        raise ValueError('Expected a nonempty vector of sample losses')
    if weights is None:
        return losses.mean()
    weights = torch.as_tensor(weights, dtype=losses.dtype, device=losses.device)
    if weights.shape != losses.shape or not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Invalid sample weights')
    if normalization == 'batch_mean':
        return (losses * weights).mean()
    if normalization == 'weight_sum':
        return (losses * weights).sum() / weights.sum()
    raise ValueError('Unknown normalization')


def _rng_state():
    import numpy as np
    import torch
    state = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if torch.backends.mps.is_available():
        state['mps'] = torch.mps.get_rng_state()
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state, *, migration=False):
    import numpy as np
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if 'mps' in state:
        if torch.backends.mps.is_available():
            torch.mps.set_rng_state(state['mps'])
        elif not migration:
            raise RuntimeError('Checkpoint requires MPS RNG support')
    if 'cuda' in state:
        if torch.cuda.is_available() and len(state['cuda']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state['cuda'])
        elif not migration:
            raise RuntimeError('Checkpoint requires matching CUDA RNG devices')


def _cpu_tree(value):
    """Portable tensor storage, including nested optimizer and strategy state."""
    import torch
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        from copy import copy
        result = copy(value)  # retain OrderedDict state_dict metadata
        for key, item in value.items(): result[key] = _cpu_tree(item)
        return result
    if isinstance(value, list): return [_cpu_tree(v) for v in value]
    if isinstance(value, tuple): return tuple(_cpu_tree(v) for v in value)
    return value


def _execution_environment(device):
    import platform
    import torch
    device = torch.device(device)
    result = {'device': str(device), 'torch': str(torch.__version__),
              'platform': platform.platform(), 'host': platform.node(), 'python': platform.python_version(),
              'threads': torch.get_num_threads(), 'cuda_version': torch.version.cuda,
              'cudnn': torch.backends.cudnn.version(),
              'cudnn_benchmark': torch.backends.cudnn.benchmark,
              'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
              'tf32_cudnn': torch.backends.cudnn.allow_tf32,
              'deterministic': torch.are_deterministic_algorithms_enabled()}
    if device.type == 'cuda':
        result['gpu'] = torch.cuda.get_device_name(device)
        result['uuid'] = str(getattr(torch.cuda.get_device_properties(device), 'uuid', ''))
        result['capability'] = torch.cuda.get_device_capability(device)
        result['device_count'] = torch.cuda.device_count()
    return result


def _handle_sigterm(function):
    """SIGTERM follows the same committed-checkpoint rollback as interruption."""
    from functools import wraps
    @wraps(function)
    def wrapped(*args, **kwargs):
        import signal
        import threading
        if not kwargs.get('execute', False) or threading.current_thread() is not threading.main_thread():
            return function(*args, **kwargs)
        previous = signal.getsignal(signal.SIGTERM)
        def interrupted(signum, frame):
            raise KeyboardInterrupt('SIGTERM: resume from the last committed checkpoint')
        signal.signal(signal.SIGTERM, interrupted)
        try:
            return function(*args, **kwargs)
        finally:
            signal.signal(signal.SIGTERM, previous)
    return wrapped


def save_checkpoint(path, payload):
    """Atomic replacement of an explicitly configured checkpoint path."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        torch.save(_cpu_tree(payload), temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path, *, trusted=False):
    import torch
    if not trusted:
        raise PermissionError('Checkpoint contains Python state; trusted=True is required')
    return torch.load(path, map_location='cpu', weights_only=False)

class _BudgetReached(Exception):
    pass


class Trainer:
    def __init__(self, model, optimizer, *, config=None, device='cpu', ledger=None,
                 scheduler=None, strategy=None, hooks=(), observations=None,
                 embedding_fn=None, gradient_fn=None, logger=None, checkpoint_identity=None):
        from src.compute import CostLedger
        from src.utils.device import validate_precision
        from src.strategies import StaticStrategy
        import torch
        self.model, self.optimizer = model, optimizer
        self.config = config or TrainingConfig()
        self.device = validate_precision(device, self.config.precision)
        self.scaler = torch.amp.GradScaler('cuda') if self.config.precision == 'float16' else None
        self.migration = False
        self.ledger = ledger or CostLedger(device=str(self.device))
        self.scheduler, self.strategy = scheduler, strategy or StaticStrategy()
        self.hooks, self.logger = tuple(hooks), logger
        self.observations = observations or ObservationRequest()
        self.embedding_fn, self.gradient_fn = embedding_fn, gradient_fn
        if self.observations.embeddings and embedding_fn is None:
            raise ValueError('Embedding observations require embedding_fn(model, images)')
        if self.observations.gradients and gradient_fn is None:
            raise ValueError('Gradient observations require gradient_fn(model, images, targets)')
        self.state = TrainingState(estimated_flops=0.0 if self.config.estimated_flops_per_sample is not None else None)
        self.identity = checkpoint_identity or {}
        self.selection = None
        self.epoch_rng = None
        self.resume_rng = None
        self._prior_compute_seconds = 0.0
        self.best_snapshot = None

    def budget_reason(self, elapsed=0):
        # Compute budget includes synchronized end-to-end training runtime plus
        # preexisting scorer/preprocessing costs, including Python/I/O overhead.
        # Stage attribution is diagnostic and must not undercount this budget.
        c, s = self.config, self.state
        for name, used, limit in (
            ('optimizer_steps', s.optimizer_steps, c.max_steps),
            ('wall_time', s.wall_seconds + elapsed, c.max_wall_seconds),
            ('compute_time', max(self.ledger.elapsed_seconds, s.wall_seconds + elapsed + getattr(self, '_prior_compute_seconds', 0.0)), c.max_compute_seconds),
            ('estimated_flops', s.estimated_flops, c.max_estimated_flops)):
            if limit is not None and used >= limit:
                return name
        return None

    def _capture_best(self, validation):
        """Clone once per validation improvement, never once per optimizer step."""
        from copy import deepcopy
        import torch
        weights = {key: value.detach().cpu().clone() if torch.is_tensor(value) else deepcopy(value)
                   for key, value in self.model.state_dict().items()}
        self.best_snapshot = {'model': weights, 'validation': dict(validation),
                              'identity': dict(self.identity), 'epoch': self.state.epoch,
                              'optimizer_steps': self.state.optimizer_steps}

    def _publish_best(self, checkpoint_path):
        # .best is a derived artifact. The durable payload is authoritative.
        path = Path(str(checkpoint_path) + '.best')
        if getattr(self, 'best_snapshot', None) is None:
            path.unlink(missing_ok=True)
        else:
            save_checkpoint(path, self.best_snapshot)

    def checkpoint(self, path=None):
        path = path or self.config.checkpoint_path
        save_checkpoint(path, {
            'version': 2, 'environment': _execution_environment(getattr(self, 'device', 'cpu')),
            'scaler': None if getattr(self, 'scaler', None) is None else self.scaler.state_dict(),
            'identity': self.identity, 'config': asdict(self.config),
            'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
            'scheduler': None if self.scheduler is None else self.scheduler.state_dict(),
            'strategy': self.strategy.state_dict(), 'state': asdict(self.state),
            'ledger': self.ledger.state_dict(), 'rng': _rng_state(),
            'epoch_rng': self.epoch_rng, 'selection': self.selection,
            'prior_compute_seconds': getattr(self, '_prior_compute_seconds', 0.0),
            'best_snapshot': getattr(self, 'best_snapshot', None)})
        self._publish_best(path)

    def restore(self, path, *, trusted=False, migration=False):
        payload = load_checkpoint(path, trusted=trusted)
        if payload['version'] not in (1, 2) or payload['identity'] != self.identity:
            raise ValueError('Checkpoint version or experiment identity mismatch')
        environment = _execution_environment(getattr(self, 'device', 'cpu'))
        if not migration and payload.get('environment', environment) != environment:
            raise ValueError('Resume environment differs; explicitly request migration for portable continuation')
        saved_config, current_config = dict(payload['config']), asdict(self.config)
        # Destination storage is portable; training semantics remain strict.
        saved_config.pop('checkpoint_path', None)
        current_config.pop('checkpoint_path', None)
        if migration:
            for key in ('precision',):
                saved_config.pop(key, None); current_config.pop(key, None)
        if saved_config != current_config:
            raise ValueError('Resume configuration differs from checkpoint')
        if (payload['scheduler'] is None) != (self.scheduler is None):
            raise ValueError('Resume scheduler mismatch')
        self.model.load_state_dict(payload['model'])
        self.optimizer.load_state_dict(payload['optimizer'])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(payload['scheduler'])
        self.strategy.load_state_dict(payload['strategy'])
        if migration and 'device' in payload['ledger']:
            self.ledger.load_state_dict(payload['ledger'], allow_device_change=True)
        else:
            self.ledger.load_state_dict(payload['ledger'])
        self.migration = migration
        if getattr(self, 'scaler', None) is not None and payload.get('scaler'):
            self.scaler.load_state_dict(payload['scaler'])
        saved_state = dict(payload['state'])
        # Legacy engines performed one optimizer update per consumed batch.
        saved_state.setdefault('consumed_batches', saved_state['optimizer_steps'])
        self.state = TrainingState(**saved_state)
        self.selection, self.epoch_rng = payload['selection'], payload['epoch_rng']
        self._prior_compute_seconds = payload.get('prior_compute_seconds', 0.0)
        self.resume_rng = payload['rng']
        _restore_rng(self.resume_rng, migration=getattr(self, 'migration', False))
        self.best_snapshot = payload.get('best_snapshot')
        self._publish_best(path)

    def _autocast(self):
        import torch
        return torch.autocast(device_type=torch.device(self.device).type, dtype=torch.float16 if self.config.precision == 'float16' else torch.bfloat16, enabled=self.config.precision != 'float32')

    def _log(self, event):
        if self.logger is not None:
            self.logger(event)

    def validate(self, loader, *, split='tuning_validation', budget_check=None):
        import torch
        import torch.nn.functional as F
        if split != 'tuning_validation':
            raise ValueError('Checkpoint selection requires tuning_validation; test and selection-validation are forbidden')
        self.model.eval()
        total, loss_sum, correct = 0, 0.0, 0
        with torch.no_grad():
            with self.ledger.measure('data_loading'):
                iterator = iter(loader)
            while True:
                if budget_check is not None and (reason := budget_check()):
                    raise _BudgetReached(reason)
                try:
                    with self.ledger.measure('data_loading'):
                        batch = next(iterator)
                except StopIteration:
                    break
                with self.ledger.measure('validation'):
                    images = batch['image'].to(self.device)
                    targets = batch['target'].to(self.device)
                    with self._autocast():
                        logits = self.model(images)
                    total += targets.numel()
                    loss_sum += F.cross_entropy(logits.float(), targets, reduction='sum').item()
                    correct += (logits.argmax(1) == targets).sum().item()
                    self.ledger.add_counts(forward_samples=targets.numel())
        if total == 0:
            raise ValueError('Empty validation loader')
        return {'loss': loss_sum / total, 'accuracy': correct / total}

    @_handle_sigterm
    def fit(self, loader_factory, *, validation_loader=None, validation_split='tuning_validation', execute=False):
        """loader_factory(epoch, selection) must enforce eligible pool membership.

        Embedding/gradient callbacks must preserve model parameters and buffers and return detached CPU tensors; no observations are retained
        by the engine. External collectors own storage limits and serialization.
        """
        if not execute:
            raise PermissionError('Training requires execute=True')
        if getattr(getattr(self, 'state', None), 'stop_reason', None) == 'interrupted_or_failed':
            raise RuntimeError('Restore the last committed checkpoint before retrying interrupted training')
        if validation_loader is not None and validation_split != 'tuning_validation':
            raise ValueError('Only tuning_validation may drive checkpoint selection')
        if self.config.early_stopping_patience is not None and validation_loader is None:
            raise ValueError('Early stopping requires tuning validation')
        if self.config.scheduler_interval == 'validation' and validation_loader is None:
            raise ValueError('Validation scheduler requires tuning validation')
        import torch
        import torch.nn.functional as F
        self.model.to(self.device)
        model_parameters = {id(parameter) for parameter in self.model.parameters()}
        optimizer_parameters = {id(parameter) for group in self.optimizer.param_groups for parameter in group['params']}
        if not optimizer_parameters.issubset(model_parameters):
            raise ValueError('Optimizer references stale parameters; move the model to the device before constructing the optimizer')
        # Moment buffers follow parameters; non-capturable/non-fused Adam step
        # counters remain on CPU, as required by PyTorch optimizer semantics.
        def move_state(value, device):
            if torch.is_tensor(value): return value.to(device)
            if isinstance(value, dict): return {k: move_state(v, device) for k, v in value.items()}
            if isinstance(value, list): return [move_state(v, device) for v in value]
            if isinstance(value, tuple): return tuple(move_state(v, device) for v in value)
            return value
        for group in self.optimizer.param_groups:
            for parameter in group['params']:
                values = self.optimizer.state.get(parameter, {})
                for key, value in values.items():
                    target = 'cpu' if key == 'step' and not (group.get('capturable') or group.get('fused')) else self.device
                    values[key] = move_state(value, target)
        if self.state.wall_seconds == 0:
            self._prior_compute_seconds = self.ledger.elapsed_seconds
        started = time.monotonic()
        self.state.stop_reason = None
        clean_boundary = False
        # Establish a recoverable boundary before any loader/strategy mutation.
        if self.config.checkpoint_path:
            self.checkpoint()
        try:
            while self.config.max_epochs is None or self.state.epoch < self.config.max_epochs:
                if reason := self.budget_reason(time.monotonic() - started):
                    self.state.stop_reason = reason
                    break
                if self.state.batch_in_epoch == 0:
                    with self.ledger.measure('subset_selection'):
                        self.selection = self.strategy.refresh(self.state)
                    self.epoch_rng = _rng_state()
                elif self.epoch_rng is not None:
                    _restore_rng(self.epoch_rng, migration=getattr(self, 'migration', False))
                with self.ledger.measure('data_loading'):
                    loader = loader_factory(self.state.epoch, self.selection)
                    iterator = iter(loader)
                    for _ in range(self.state.batch_in_epoch):
                        next(iterator)
                    if self.resume_rng is not None:
                        if self.state.batch_in_epoch > 0:
                            _restore_rng(self.resume_rng, migration=getattr(self, 'migration', False))
                        self.resume_rng = None
                self.model.train()
                epoch_steps = self.state.batch_in_epoch
                while True:
                    if reason := self.budget_reason(time.monotonic() - started):
                        self.state.stop_reason = reason
                        break
                    try:
                        with self.ledger.measure('data_loading'):
                            batch = next(iterator)
                    except StopIteration:
                        break
                    with self.ledger.measure('transfer'):
                        images = batch['image'].to(self.device)
                        targets = batch['target'].to(self.device)
                    ids = tuple(batch['sample_id'])
                    if len(ids) != targets.numel():
                        raise ValueError('Batch sample IDs are not aligned')
                    self.optimizer.zero_grad(set_to_none=True)
                    with self.ledger.measure('forward'), self._autocast():
                        logits = self.model(images)
                        losses = F.cross_entropy(logits, targets, reduction='none')
                        loss = weighted_loss(losses, batch.get('weight'), self.config.weight_normalization)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite training loss')
                    with self.ledger.measure('method_overhead'):
                        request = self.observations
                        observation = StepObservation(ids, self.state.optimizer_steps + 1, loss.detach().item())
                        if request.losses: observation.losses = losses.detach().cpu()
                        if request.logits: observation.logits = logits.detach().cpu()
                        if request.probabilities: observation.probabilities = logits.detach().softmax(1).cpu()
                        if request.embeddings:
                            with self.ledger.measure('embedding_extraction'), torch.no_grad():
                                observation.embeddings = self.embedding_fn(self.model, images).detach().cpu()
                        if request.gradients:
                            with self.ledger.measure('per_example_gradients'):
                                observation.gradients = self.gradient_fn(self.model, images, targets)
                            self.ledger.add_counts(per_example_gradients=targets.numel())
                            self.optimizer.zero_grad(set_to_none=True)
                    with self.ledger.measure('backward'):
                        if self.scaler is None: loss.backward()
                        else: self.scaler.scale(loss).backward()
                    with self.ledger.measure('optimizer'):
                        updated = True
                        if self.scaler is None:
                            self.optimizer.step()
                        else:
                            previous_scale = self.scaler.get_scale()
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            updated = self.scaler.get_scale() >= previous_scale
                    n = targets.numel()
                    self.state.optimizer_steps += int(updated)
                    self.state.consumed_batches += 1
                    self.state.skipped_optimizer_steps += int(not updated)
                    self.state.processed_samples += n
                    self.state.batch_in_epoch += 1
                    epoch_steps += 1
                    if self.config.estimated_flops_per_sample is not None:
                        self.state.estimated_flops += n * self.config.estimated_flops_per_sample
                    self.ledger.add_counts(optimizer_steps=int(updated), processed_samples=n, forward_samples=n, backward_samples=n)
                    with self.ledger.measure('method_overhead'):
                        self.strategy.observe(observation)
                        for hook in self.hooks: hook(observation, self.state)
                    with self.ledger.measure('method_overhead'):
                        self._log({'event': 'step', 'step': self.state.optimizer_steps,
                                   'consumed_batches': self.state.consumed_batches,
                                   'optimizer_updated': updated, 'loss': observation.mean_loss})
                        if updated and self.scheduler is not None and self.config.scheduler_interval == 'step': self.scheduler.step()
                    if self.config.checkpoint_path and self.config.checkpoint_every_steps and self.state.optimizer_steps % self.config.checkpoint_every_steps == 0:
                        self.state.wall_seconds += time.monotonic() - started
                        started = time.monotonic()
                        self.checkpoint()
                if self.state.stop_reason:
                    break
                if epoch_steps == 0:
                    raise ValueError('Empty training loader')
                validation = None if validation_loader is None else self.validate(validation_loader, split=validation_split, budget_check=lambda: self.budget_reason(time.monotonic() - started))
                if validation is not None:
                    if validation['loss'] < self.state.best_validation_loss - self.config.min_delta:
                        self.state.best_validation_loss, self.state.bad_epochs = validation['loss'], 0
                        if self.config.checkpoint_path:
                            with self.ledger.measure('checkpoint'):
                                self._capture_best(validation)
                    else:
                        self.state.bad_epochs += 1
                with self.ledger.measure('method_overhead'):
                    if self.scheduler is not None:
                        if self.config.scheduler_interval == 'epoch': self.scheduler.step()
                        elif self.config.scheduler_interval == 'validation': self.scheduler.step(validation['loss'])
                    event = {'event': 'epoch', 'epoch': self.state.epoch, 'validation': validation, 'steps': self.state.optimizer_steps, 'consumed_batches': self.state.consumed_batches}
                    self.state.history.append(event)
                    self._log(event)
                self.state.epoch += 1
                self.state.batch_in_epoch = 0
                if self.config.early_stopping_patience is not None and self.state.bad_epochs >= self.config.early_stopping_patience:
                    self.state.stop_reason = 'early_stopping'
                    break
            self.state.stop_reason = self.state.stop_reason or 'max_epochs'
            clean_boundary = True
        except _BudgetReached as exc:
            self.state.stop_reason = str(exc)
            clean_boundary = True
        except BaseException:
            self.state.stop_reason = 'interrupted_or_failed'
            raise
        finally:
            self.state.wall_seconds += time.monotonic() - started
            if clean_boundary and self.config.checkpoint_path:
                self.checkpoint()
        return self.state
