"""Explicit, dry-by-default research operations; paths resolve from project cwd."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from src.utils.config import load_config, validate_config, content_hash, file_hash
from src.utils.results import ExperimentStore, write_json


def seed_pairs(config):
    def values(key):
        value = config['seeds'][key]
        return value if isinstance(value, list) else [value]
    initial, training = values('initialization'), values('training')
    if len(initial) != len(training):
        raise ValueError('Initialization and training seeds must be paired with equal lengths')
    return list(zip(initial, training))


def verify_manifest(config):
    from src.data.manifest import DatasetManifest
    manifest = DatasetManifest.load(config['dataset']['manifest'])
    if manifest.dataset != config['dataset']['name']:
        raise ValueError('Manifest dataset does not match configuration')
    fields = ('train_split', 'validation_split') if manifest.dataset == 'iwildcam' else ('train_split', 'validation_split', 'test_split')
    for field in fields:
        name = config['dataset'][field]
        if not manifest.splits.get(name):
            raise ValueError(f'Missing or empty required split: {name}')
    if manifest.metadata.get('split_seed') != config['seeds']['split']:
        raise ValueError('Manifest split seed differs from configuration')
    if any(r.target >= config['model']['num_classes'] for r in manifest.records):
        raise ValueError('Manifest target exceeds model class count')
    expected = config['dataset'].get('manifest_hash')
    if expected and expected != manifest.manifest_hash:
        raise ValueError('Manifest content hash mismatch')
    return manifest


def training_config(config, checkpoint):
    from src.training import TrainingConfig
    b, t = config['budget'], config['training']
    return TrainingConfig(max_epochs=b.get('epochs'), max_steps=b.get('optimizer_steps'),
        max_wall_seconds=b.get('wall_seconds'), max_compute_seconds=b.get('compute_seconds'),
        max_estimated_flops=b.get('estimated_flops'),
        estimated_flops_per_sample=b.get('estimated_flops_per_sample'),
        precision=t['precision'], weight_normalization=t.get('weight_normalization', 'batch_mean'),
        early_stopping_patience=t.get('early_stopping_patience'), min_delta=t.get('min_delta', 0),
        checkpoint_path=str(checkpoint), checkpoint_every_steps=t.get('checkpoint_every_steps'),
        scheduler_interval=config.get('scheduler', {}).get('unit', 'epoch'))


def plan_experiment(config):
    validate_config(config)
    seed_pairs(config)
    if config['model']['initialization'] == 'pretrained' and not config['model'].get('weights'):
        raise ValueError('Pretrained initialization requires an explicit weights enum or DEFAULT')
    training_config(config, 'checkpoint.pt')
    result = {'operation': 'run', 'execute': False, 'experiment_id': config['experiment_id'],
              'config_hash': content_hash(config), 'seed_pairs': seed_pairs(config),
              'budget': config['budget'], 'manifest_available': Path(config['dataset']['manifest']).is_file(),
              'test_evaluation': 'separate explicit evaluate command only'}
    if result['manifest_available']:
        manifest = verify_manifest(config)
        result.update(manifest_hash=manifest.manifest_hash, eligible_samples=len(manifest.splits[config['dataset']['train_split']]))
    return result


def make_strategy(config, manifest, strategy=None, selection_artifact=None):
    from src.strategies import StaticStrategy
    from src.selectors import SelectionResult
    ids = manifest.splits[config['dataset']['train_split']]
    if strategy is not None:
        return strategy
    if config['scoring']['method'] != 'none':
        raise ValueError('Academic scoring methods are not implemented; inject a strategy through the Python API')
    method = config['selection']['method']
    options = config['selection'].get('options', {})
    seed = config['seeds']['selection']
    ratio = config['selection']['pruning_ratio']
    if method == 'random':
        import numpy as np
        import math
        count = max(1, math.floor(len(ids) * (1 - ratio)))
        chosen = np.random.default_rng(seed).choice(len(ids), count, replace=False)
        return StaticStrategy(SelectionResult(tuple(ids[i] for i in chosen)))
    if method == 'infobatch':
        from src.strategies.infobatch import InfoBatchStrategy
        return InfoBatchStrategy(ids, num_epochs=config['budget']['epochs'], seed=seed,
                                 prune_ratio=ratio, **options)
    if method == 'repb':
        import numpy as np
        from src.strategies.repb import RePBStrategy
        ordered = np.random.default_rng(seed).permutation(ids).tolist()
        return RePBStrategy(ordered, num_epochs=config['budget']['epochs'], seed=seed,
                            prune_ratio=ratio, **options)
    if method == 'orderdp':
        from src.strategies.orderdp import OrderDPStrategy
        return OrderDPStrategy(ids, seed=seed, **options)
    if config['selection']['method'] == 'full_dataset':
        if config['selection']['pruning_ratio'] != 0:
            raise ValueError('Full dataset selection requires zero pruning')
        return StaticStrategy(SelectionResult(ids))
    if config['selection']['method'] == 'manifest_ids':
        obj = selection_artifact if selection_artifact is not None else json.loads(Path(config['selection']['options']['path']).read_text())
        if obj.get('manifest_hash') != manifest.manifest_hash:
            raise ValueError('Selection artifact manifest hash mismatch')
        selection = SelectionResult(tuple(obj['sample_ids']),
            None if obj.get('weights') is None else tuple(obj['weights']))
        selection.validate_pool(ids)
        import math
        expected = max(1, math.floor(len(ids) * (1 - config['selection']['pruning_ratio'])))
        if len(selection.sample_ids) != expected:
            raise ValueError('Selection artifact retained count differs from pruning ratio')
        return StaticStrategy(selection)
    raise ValueError('Unknown/unimplemented selection; inject a strategy through the Python API')


def build_components(config, manifest, initial_seed, training_seed, store, strategy=None):
    import torch
    from src.models import ModelConfig, build_model
    from src.training import Trainer, ObservationRequest
    from src.data.loading import dataset_from_manifest, build_transforms, LoaderConfig, loader_factory, make_loader
    from src.utils.device import seed_everything, resolve_device
    seed_everything(training_seed)
    d, m, t, o = config['dataset'], config['model'], config['training'], config['optimizer']
    model = build_model(ModelConfig(m['architecture'], m['num_classes'], m['input_resolution'], initial_seed,
                                  m.get('weights') if m['initialization'] == 'pretrained' else None))
    model.to(resolve_device(config['device']))
    options = {k: v for k, v in o.items() if k not in ('name', 'learning_rate')}
    optimizer = {'sgd': torch.optim.SGD, 'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[o['name']](model.parameters(), lr=o['learning_rate'], **options)
    schedule = config.get('scheduler', {'name': 'none'})
    schedulers = {'step': torch.optim.lr_scheduler.StepLR, 'cosine': torch.optim.lr_scheduler.CosineAnnealingLR,
                  'plateau': torch.optim.lr_scheduler.ReduceLROnPlateau}
    scheduler = None if schedule['name'] == 'none' else schedulers[schedule['name']](optimizer, **schedule.get('options', {}))
    train = dataset_from_manifest(manifest, d['root'], d['train_split'], build_transforms(d['name'], m['input_resolution'], training=True))
    validation = dataset_from_manifest(manifest, d['root'], d['validation_split'], build_transforms(d['name'], m['input_resolution']))
    loader_config = LoaderConfig(batch_size=t['batch_size'], num_workers=d.get('num_workers', 0), seed=training_seed, pin_memory=d.get('pin_memory', False),
        shuffle=config['selection']['method'] not in {'infobatch', 'repb', 'orderdp'})
    identity = json.loads((store.path / 'identity.json').read_text())
    def logger(event):
        with (store.path / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
    trainer = Trainer(model, optimizer, config=training_config(config, store.path / 'checkpoint.pt'),
        device=config['device'], scheduler=scheduler, strategy=make_strategy(config, manifest, strategy),
        logger=logger, checkpoint_identity=identity,
        observations=ObservationRequest(losses=config['selection']['method'] in {'infobatch', 'repb', 'orderdp'}))
    return trainer, loader_factory(train, loader_config), make_loader(validation, LoaderConfig(batch_size=t['batch_size'], num_workers=d.get('num_workers', 0), shuffle=False, seed=training_seed))


def map_paths(config, mappings=()):
    import copy
    effective = copy.deepcopy(config)
    pairs = []
    for mapping in mappings:
        old, sep, new = mapping.partition('=')
        if not sep or not old or not new:
            raise ValueError('Path mapping requires OLD=NEW')
        pairs.append((Path(old), Path(new)))
    def relocate(value):
        for old, new in sorted(pairs, key=lambda p: len(str(p[0])), reverse=True):
            try:
                return str(new / Path(value).relative_to(old))
            except ValueError:
                pass
        return value
    for key in ('root', 'manifest'):
        effective['dataset'][key] = relocate(effective['dataset'][key])
    if 'results_root' in effective:
        effective['results_root'] = relocate(effective['results_root'])
    if effective['selection'].get('options', {}).get('path'):
        effective['selection']['options']['path'] = relocate(effective['selection']['options']['path'])
    return effective


from contextlib import contextmanager, ExitStack


@contextmanager
def run_lock(directory):
    """Process-lifetime advisory exclusive lock; kernel releases it after SIGKILL."""
    import fcntl
    with (Path(directory) / '.execution.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Run already has an active execution lock') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def execute_experiment(config, *, execute=False, strategy_factory=None, resume=None, trusted=False,
                       path_maps=(), initialize_from=None, recover_orphaned=False):
    with ExitStack() as locks:
        if execute and resume:
            locks.enter_context(run_lock(resume))
        return _execute_experiment(config, execute=execute, strategy_factory=strategy_factory,
            resume=resume, trusted=trusted, path_maps=path_maps, initialize_from=initialize_from,
            recover_orphaned=recover_orphaned, locks=locks)


def _execute_experiment(config, *, execute=False, strategy_factory=None, resume=None, trusted=False,
                        path_maps=(), initialize_from=None, recover_orphaned=False, locks=None):
    original_config = config
    from src.utils.config import resolve_config_paths
    config = resolve_config_paths(map_paths(config, path_maps))
    if resume and initialize_from:
        raise ValueError('Model transfer requires a new run')
    if initialize_from and execute and not trusted:
        raise PermissionError('Model transfer requires --trust-checkpoint')
    if not execute:
        return {**plan_experiment(config), 'path_maps': list(path_maps), 'initialize_from': initialize_from}
    plan_experiment(config)
    from src.utils.device import resolve_device, environment_info, comparison_fingerprint
    resolve_device(config['device'])
    from src.utils.device import seed_everything
    seed_everything(seed_pairs(config)[0][1])
    environment = environment_info(config['device'])
    shared_conditions = {key: original_config.get(key) for key in ('model', 'optimizer', 'scheduler', 'budget')}
    shared_conditions['training'] = {key: original_config['training'].get(key) for key in
        ('batch_size', 'precision', 'weight_normalization', 'early_stopping_patience', 'min_delta')}
    shared_conditions['split_seed'] = original_config['seeds']['split']
    shared_conditions['dataset'] = {key: original_config['dataset'].get(key) for key in
        ('name', 'train_split', 'validation_split', 'test_split')}
    shared_conditions['transform_policy'] = 'build_transforms-v1'
    fingerprint = content_hash({'runtime': comparison_fingerprint(original_config, environment),
                                'shared_training_conditions': shared_conditions})
    source_hash = None
    if initialize_from:
        source_path = Path(initialize_from)
        source_path = source_path / 'checkpoint.pt' if source_path.is_dir() else source_path
        source_hash = file_hash(source_path)
        fingerprint = content_hash({'execution': fingerprint, 'initialization_weights': source_hash})
    manifest = verify_manifest(config)
    if config['training']['method'] == 'dynamic' and strategy_factory is None and config['selection']['method'] not in {'infobatch', 'repb', 'orderdp'}:
        raise ValueError('Dynamic training requires strategy_factory through the Python API')
    if strategy_factory is not None and config['training']['method'] != 'dynamic':
        raise ValueError('strategy_factory requires training.method=dynamic')
    selection_artifact = None
    if config['selection']['method'] == 'manifest_ids':
        selection_artifact = json.loads(Path(config['selection']['options']['path']).read_text())
    if config['training'].get('sample_observations'):
        raise ValueError('Observation collection requires the Python Trainer hook API with an explicit bounded sink')
    pairs = seed_pairs(config)
    if resume:
        if not trusted:
            raise PermissionError('Resume requires --trust-checkpoint for your own trusted output')
        store = ExperimentStore(resume)
        identity = json.loads((store.path / 'identity.json').read_text())
        if identity['config_hash'] != content_hash(original_config) or identity['manifest_hash'] != file_hash(config['dataset']['manifest']):
            raise ValueError('Resume config or manifest hash mismatch')
        status = json.loads((store.path / 'status.json').read_text())['status']
        if status != 'interrupted' and not (status == 'running' and recover_orphaned):
            raise ValueError('Resume requires interrupted status; orphaned running runs require --recover-orphaned')
        if config['dataset'].get('num_workers', 0) != 0:
            raise ValueError('Exact resume currently requires num_workers=0')
        if (store.path / 'initialization-provenance.json').exists():
            source_hash = json.loads((store.path / 'initialization-provenance.json').read_text())['sha256']
            fingerprint = content_hash({'execution': fingerprint, 'initialization_weights': source_hash})
        attempts = sorted(store.path.glob('execution-attempt-*.json'))
        if not attempts or json.loads(attempts[-1].read_text())['comparison_fingerprint'] != fingerprint:
            raise ValueError('Strict resume requires matching recorded hardware and training context; transfer into a new run instead')
        pairs = [tuple(identity['seed'])]
        if selection_artifact is not None:
            saved = json.loads((store.path / 'selection.json').read_text())
            if saved['content_hash'] != content_hash(selection_artifact) or saved['artifact'] != selection_artifact:
                raise ValueError('Static selection artifact changed since the original run')
        if status == 'running':
            from src.training import load_checkpoint
            checkpoint = load_checkpoint(store.path / 'checkpoint.pt', trusted=True)
            if checkpoint.get('identity') != identity:
                raise ValueError('Orphaned checkpoint identity mismatch')
            store.set_status('interrupted', detail='Explicit orphan recovery after exclusive lock and provenance validation')
    outputs = []
    used_strategies = []
    for initial, training in pairs:
        from src.compute import CostLedger
        strategy_ledger = CostLedger(config['device'])
        with strategy_ledger.measure('method_overhead'):
            strategy = strategy_factory(initial, training) if strategy_factory is not None else make_strategy(config, manifest, selection_artifact=selection_artifact)
        if any(strategy is prior for prior in used_strategies):
            raise ValueError('strategy_factory must return a fresh independent strategy per seed')
        used_strategies.append(strategy)
        if not resume:
            store = ExperimentStore.create(config.get('results_root', 'results'), original_config,
                        manifest_path=config['dataset']['manifest'], seed=[initial, training])
            locks.enter_context(run_lock(store.path))
            store.save('environment.json', environment)
            if selection_artifact is not None:
                store.save('selection.json', {'content_hash': content_hash(selection_artifact), 'artifact': selection_artifact})
            store.save('manifest-reference.json', {'content_hash': manifest.manifest_hash,
                'file_hash': file_hash(config['dataset']['manifest']), 'path': config['dataset']['manifest']})
        attempt = len(list(store.path.glob('execution-attempt-*.json'))) + 1
        store.save(f'execution-attempt-{attempt:04d}.json', {
            'environment': environment, 'comparison_fingerprint': fingerprint,
            'precision': config['training']['precision'], 'budget': config['budget'],
            'shared_training_conditions': shared_conditions,
            'seed': [initial, training], 'resumed': bool(resume), 'path_maps': list(path_maps),
            'effective_paths': {'root': config['dataset']['root'], 'manifest': config['dataset']['manifest'], 'results': str(store.path)},
            'manifest_file_hash': file_hash(config['dataset']['manifest']), 'initialization_weights_hash': source_hash})
        store.set_status('running')
        import time
        from src.utils.device import synchronize
        from src.compute import CostLedger
        started = time.perf_counter() - strategy_ledger.elapsed_seconds
        try:
            synchronize(config['device'])
            setup_ledger = CostLedger(config['device'])
            setup_ledger.records.extend(strategy_ledger.records)
            with setup_ledger.measure('dataset_preprocessing'):
                trainer, factory, validation = build_components(config, manifest, initial, training, store, strategy)
            if initialize_from:
                from src.training import load_checkpoint
                source = Path(initialize_from)
                if source.is_dir():
                    source = source / 'checkpoint.pt'
                payload = load_checkpoint(source, trusted=True)
                trainer.model.load_state_dict(payload['model'], strict=True)
                store.save('initialization-provenance.json', {'checkpoint': str(source), 'sha256': file_hash(source),
                    'source_identity': payload.get('identity'), 'policy': 'model_only_fresh_optimizer_rng_budget'})
            if resume:
                trainer.restore(store.path / 'checkpoint.pt', trusted=True)
                trim_events_to_checkpoint(store.path / 'events.jsonl', trainer.state)
            if hasattr(trainer.ledger, 'records'):
                trainer.ledger.records[:0] = setup_ledger.records
            # Include setup in the run wall budget before entering the training loop.
            if hasattr(trainer, 'state'):
                trainer.state.wall_seconds += time.perf_counter() - started
            state = trainer.fit(factory, validation_loader=validation,
                                validation_split=config['dataset']['validation_split'], execute=True)
            summary = asdict(state)
            if not __import__('math').isfinite(summary['best_validation_loss']):
                summary['best_validation_loss'] = None
            store.save('training-summary.json', summary)
            synchronize(config['device'])
            costs = trainer.ledger.to_dict()
            costs['current_execution_wall_seconds'] = time.perf_counter() - started
            costs['wall_boundary'] = 'current invocation setup/model/data construction through fit and summary; evaluation is separately accounted'
            store.save('costs.json', costs)
            store.set_status('completed')
        except KeyboardInterrupt:
            resumable = (store.path / 'checkpoint.pt').exists()
            store.set_status('interrupted' if resumable else 'failed', detail='KeyboardInterrupt; durable checkpoint available' if resumable else 'Interrupted before initial checkpoint; create a new run')
            raise
        except Exception as exc:
            store.set_status('failed', detail=f'{type(exc).__name__}: {exc}')
            raise
        outputs.append(str(store.path))
    return {'runs': outputs}




def trim_events_to_checkpoint(path, state):
    """Atomically discard uncommitted step/epoch events before replay."""
    import os
    import tempfile
    path = Path(path)
    if not path.exists():
        return
    kept = []
    lines = path.read_text().splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not line.endswith('\n'):
                break
            raise ValueError('Corrupt interior event log record')
        if event.get('event') == 'step' and 'consumed_batches' in event:
            if event['consumed_batches'] > state.consumed_batches:
                continue
        elif event.get('event') == 'step' and event['step'] > state.optimizer_steps:
            continue
        if event.get('event') == 'epoch' and event['epoch'] >= state.epoch:
            continue
        kept.append(json.dumps(event, allow_nan=False))
    fd, temp = tempfile.mkstemp(prefix='.events-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(''.join(line + '\n' for line in kept))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def evaluation_fingerprint(config, environment, split):
    from src.utils.device import comparison_fingerprint
    evaluation_config = {**config, 'training': {**config['training'], 'precision': 'float32'},
                         'dataset': {**config['dataset'], 'num_workers': 0, 'pin_memory': False}}
    return content_hash({'runtime': comparison_fingerprint(evaluation_config, environment),
        'batch_size': config['training']['batch_size'], 'model': config['model'], 'split': split,
        'transform_policy': 'build_transforms-v1-held-out', 'precision': 'float32'})


def evaluate_run(run_dir, *, execute=False, final_test=False, trusted=False, path_maps=()):
    directory = Path(run_dir)
    original_config = load_config(directory / 'config.json')
    from src.utils.config import resolve_config_paths
    config = resolve_config_paths(map_paths(original_config, path_maps))
    split = config['dataset']['test_split' if final_test else 'validation_split']
    if not execute:
        return {'operation': 'evaluate', 'execute': False, 'split': split, 'run_dir': str(directory)}
    if not trusted:
        raise PermissionError('Evaluation requires --trust-checkpoint for your own trusted output')
    if json.loads((directory / 'status.json').read_text())['status'] != 'completed':
        raise ValueError('Evaluation requires a completed run')
    output = directory / ('final-test.json' if final_test else 'validation-evaluation.json')
    if output.exists():
        raise FileExistsError(output)
    manifest = verify_manifest(config)
    identity = json.loads((directory / 'identity.json').read_text())
    if identity['config_hash'] != content_hash(original_config) or identity['manifest_hash'] != file_hash(config['dataset']['manifest']):
        raise ValueError('Evaluation config or manifest hash mismatch')
    from src.training import load_checkpoint
    from src.models import ModelConfig, build_model
    from src.data.loading import dataset_from_manifest, build_transforms, make_loader, LoaderConfig
    from src.evaluation import evaluate_model
    from src.compute import CostLedger
    checkpoint = directory / 'checkpoint.pt.best'
    if not checkpoint.exists():
        checkpoint = directory / 'checkpoint.pt'
    payload = load_checkpoint(checkpoint, trusted=True)
    if payload['identity'] != identity:
        raise ValueError('Evaluation checkpoint identity mismatch')
    m, d = config['model'], config['dataset']
    # Restoring full checkpoint state needs no pretrained acquisition.
    model = build_model(ModelConfig(m['architecture'], m['num_classes'], m['input_resolution'], identity['seed'][0]))
    model.load_state_dict(payload['model'])
    if final_test and d['name'] == 'iwildcam':
        from src.data import add_iwildcam_test_split
        manifest = add_iwildcam_test_split(manifest, d['root'])
    dataset = dataset_from_manifest(manifest, d['root'], split, build_transforms(d['name'], m['input_resolution']))
    loader = make_loader(dataset, LoaderConfig(batch_size=config['training']['batch_size'], shuffle=False))
    ledger = CostLedger(config['device'])
    metrics = evaluate_model(model, loader, device=config['device'], split=split,
             purpose='final_report' if final_test else 'development', final_test_authorized=final_test, ledger=ledger)
    from src.utils.device import environment_info, comparison_fingerprint
    evaluation_environment = environment_info(config['device'])
    result = {'split': split, 'checkpoint': str(checkpoint), 'metrics': metrics, 'costs': ledger.to_dict(),
              'environment': evaluation_environment,
              'evaluation_execution_fingerprint': evaluation_fingerprint(config, evaluation_environment, split), 'path_maps': list(path_maps),
              'checkpoint_sha256': file_hash(checkpoint), 'identity': identity,
              'training_execution_fingerprint': json.loads(sorted(directory.glob('execution-attempt-*.json'))[-1].read_text())['comparison_fingerprint']
                  if list(directory.glob('execution-attempt-*.json')) else None}
    write_json(output, result)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('check-environment')
    for name in ('validate-config', 'run', 'resume', 'benchmark'):
        q = sub.add_parser(name)
        q.add_argument('--config', required=True)
        if name != 'validate-config':
            group = q.add_mutually_exclusive_group()
            group.add_argument('--execute', action='store_true')
            group.add_argument('--dry-run', action='store_true')
        if name in ('run', 'resume'):
            q.add_argument('--path-map', action='append', default=[])
        if name == 'run':
            q.add_argument('--initialize-from')
            q.add_argument('--trust-checkpoint', action='store_true')
        if name == 'resume':
            q.add_argument('--run-dir', required=True)
            q.add_argument('--recover-orphaned', action='store_true')
            q.add_argument('--trust-checkpoint', action='store_true')
        if name == 'benchmark':
            q.add_argument('--output')
    for name in ('acquire-data', 'prepare-data'):
        q = sub.add_parser(name)
        q.add_argument('--dataset', choices=('cifar100', 'places365', 'iwildcam'), required=True)
        q.add_argument('--root', default='data')
        group = q.add_mutually_exclusive_group()
        group.add_argument('--execute', action='store_true')
        group.add_argument('--dry-run', action='store_true')
        if name == 'prepare-data':
            q.add_argument('--output', required=True)
            q.add_argument('--seed', type=int, default=101)
            q.add_argument('--validation-count', type=int, default=None)
            q.add_argument('--selection-validation-count', type=int, default=0)
            q.add_argument('--training-count', type=int)
            q.add_argument('--checksums', help='JSON mapping of relative source files to trusted SHA-256 values')
    q = sub.add_parser('inspect')
    q.add_argument('--run-dir', required=True)
    q = sub.add_parser('evaluate')
    q.add_argument('--run-dir', required=True)
    q.add_argument('--path-map', action='append', default=[])
    q.add_argument('--final-test', action='store_true')
    q.add_argument('--trust-checkpoint', action='store_true')
    group = q.add_mutually_exclusive_group()
    group.add_argument('--execute', action='store_true')
    group.add_argument('--dry-run', action='store_true')
    return p


def dispatch(args):
    command = args.command
    if command == 'check-environment':
        from src.utils.device import environment_info
        return environment_info()
    if command == 'validate-config':
        config = load_config(args.config)
        return plan_experiment(config)
    if command in ('run', 'resume'):
        return execute_experiment(load_config(args.config), execute=args.execute,
                resume=getattr(args, 'run_dir', None), trusted=getattr(args, 'trust_checkpoint', False),
                path_maps=args.path_map, initialize_from=getattr(args, 'initialize_from', None),
                recover_orphaned=getattr(args, 'recover_orphaned', False))
    if command in ('acquire-data', 'prepare-data'):
        if not args.execute:
            return {'operation': command, 'execute': False, 'dataset': args.dataset, 'root': args.root}
        from src.data.loading import load_dataset, prepare_manifest
        if command == 'acquire-data' and args.dataset == 'iwildcam':
            raise PermissionError('iWildCam must be mounted locally; this CLI never downloads it')
        if command == 'acquire-data':
            for split in ('train', 'test' if args.dataset == 'cifar100' else 'val'):
                load_dataset(args.dataset, args.root, split, download=True, allow_download=True)
            return {'acquired': args.dataset, 'root': args.root}
        if Path(args.output).exists():
            raise FileExistsError(args.output)
        manifest = prepare_manifest(args.dataset, args.root, seed=args.seed,
            validation_count=(args.validation_count if args.validation_count is not None or args.dataset == 'iwildcam' else 5000), selection_validation_count=args.selection_validation_count,
            training_count=args.training_count, expected_sha256=None if not args.checksums else json.loads(Path(args.checksums).read_text()))
        manifest.save(args.output)
        return {'manifest': args.output, 'content_hash': manifest.manifest_hash,
                'split_counts': {k: len(v) for k, v in manifest.splits.items()}}
    if command == 'inspect':
        directory = Path(args.run_dir)
        return {path.name: json.loads(path.read_text()) for path in sorted(directory.glob('*.json'))}
    if command == 'benchmark':
        from src.benchmarks import validate_benchmark_config, run_benchmarks
        config = validate_benchmark_config(json.loads(Path(args.config).read_text()))
        if args.execute and not args.output:
            raise ValueError('Benchmark execution requires --output for auditable results')
        if args.output and Path(args.output).exists():
            raise FileExistsError(args.output)
        result = run_benchmarks(config, execute=args.execute)
        if args.execute:
            write_json(args.output, result)
        return result
    if command == 'evaluate':
        return evaluate_run(args.run_dir, execute=args.execute, final_test=args.final_test, trusted=args.trust_checkpoint, path_maps=args.path_map)
    raise ValueError('Unknown operation')


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
    except (ValueError, PermissionError, FileNotFoundError, FileExistsError, RuntimeError, KeyError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
