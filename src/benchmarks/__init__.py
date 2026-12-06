"""Opt-in synthetic hardware workloads with bounded sizes and synchronized timing.

No work executes at import or dry-run. These are synthetic microbenchmarks, not
real-image decoding throughput or scientific baseline comparisons.
"""
from dataclasses import dataclass
import math
import time
from src.compute import CostLedger, memory_snapshot
from src.utils.device import resolve_device, seed_everything, environment_info

WORKLOADS = ('training', 'forward', 'backward', 'per_example_gradients', 'embedding',
             'dataloader', 'memory', 'pairwise_similarity', 'neighbor_search', 'selection')
STAGE = dict(training='final_training', forward='forward', backward='backward',
             per_example_gradients='per_example_gradients', embedding='embedding_extraction',
             dataloader='data_loading', memory='method_overhead', pairwise_similarity='graph_construction',
             neighbor_search='graph_construction', selection='subset_selection')


def validate_benchmark_config(config):
    required = {'device', 'seed', 'sample_count', 'batch_size', 'warmup_iterations', 'repetitions',
                'input_shape', 'num_classes', 'embedding_dim', 'neighbors', 'max_wall_seconds', 'workloads'}
    if missing := required - config.keys():
        raise ValueError(f'Missing benchmark fields: {sorted(missing)}')
    if config.keys() - required - {'model', 'num_workers', 'max_tensor_bytes', 'precision', 'dataset'}:
        raise ValueError('Unknown benchmark configuration fields')
    import re
    if not isinstance(config['device'], str) or not re.fullmatch(r'cpu|mps|cuda(?::[0-9]+)?', config['device']):
        raise ValueError('Explicit cpu, mps, cuda or cuda:N device required')
    if config.get('precision', 'float32') != 'float32':
        raise ValueError('Synthetic benchmarks currently support float32 only')
    for key in ('seed', 'sample_count', 'batch_size', 'warmup_iterations', 'repetitions', 'num_classes', 'embedding_dim', 'neighbors'):
        lower = 0 if key in {'seed', 'warmup_iterations'} else 1
        if type(config[key]) is not int or config[key] < lower:
            raise ValueError(f'{key} must be integer >= {lower}')
    shape = config['input_shape']
    if not isinstance(shape, list) or len(shape) != 3 or any(type(x) is not int or x < 1 for x in shape) or shape[0] != 3 or shape[1] != shape[2] or shape[1] < 8:
        raise ValueError('input_shape must be [3, resolution>=8, same resolution]')
    if config['num_classes'] < 2 or config['neighbors'] >= config['sample_count']:
        raise ValueError('Need >=2 classes and neighbors < sample_count')
    if config['batch_size'] > config['sample_count']:
        raise ValueError('batch_size cannot exceed sample_count')
    if not isinstance(config['max_wall_seconds'], (int, float)) or isinstance(config['max_wall_seconds'], bool) or not math.isfinite(config['max_wall_seconds']) or config['max_wall_seconds'] <= 0:
        raise ValueError('Positive finite wall limit required')
    names = config['workloads']
    if not isinstance(names, list) or not names or len(set(names)) != len(names) or any(n not in WORKLOADS for n in names):
        raise ValueError('Provide unique known workloads')
    workers = config.get('num_workers', 0)
    if type(workers) is not int or workers < 0:
        raise ValueError('num_workers must be a nonnegative integer')
    from src.models import available_models
    if config.get('model', 'lightweight_cnn') not in available_models():
        raise ValueError('Unknown benchmark model')
    cap = config.get('max_tensor_bytes', 268435456)
    if type(cap) is not int or cap < 1:
        raise ValueError('Positive max_tensor_bytes required')
    if 'dataset' in config:
        source = config['dataset']
        if source.get('name') != 'iwildcam' or not source.get('root') or source.get('split', 'train') != 'train':
            raise ValueError('Disk benchmarks require local iWildCam train split')
        if config['num_classes'] != 182:
            raise ValueError('iWildCam requires 182 classifier outputs')
        if set(names) - {'training', 'forward', 'embedding', 'dataloader', 'memory'}:
            raise ValueError('Disk benchmark supports training, forward, embedding, dataloader and memory')
        buffer_bytes = 4 * config['batch_size'] * math.prod(shape) * (1 + workers * 2)
        if buffer_bytes > cap:
            raise ValueError('Prefetched input buffer estimate exceeds max_tensor_bytes')
        return config
    # Lower bound for synthetic buffers; activations/model/worker copies add memory.
    buffer_bytes = 4*(config['sample_count']*math.prod(shape) + config['sample_count']*config['embedding_dim'] + config['batch_size']*config['sample_count'])
    if buffer_bytes > cap:
        raise ValueError('Synthetic buffer lower bound exceeds max_tensor_bytes')
    return config


@dataclass
class Workload:
    """prepare executes outside stage timing; step returns processed item count.

    A callback may implement a real disk loader or future selector. No callback
    runs during planning. prepare/step should honor the supplied deadline check.
    """
    step: object
    prepare: object = lambda: None
    description: str = ''


def _build_workloads(config, check_deadline):
    """Construction is inside opt-in execution only; never acquires weights/data."""
    import torch
    import torch.nn.functional as F
    from src.models import ModelConfig, build_model
    from src.data.loading import LoaderConfig, make_loader
    n, b, d = config['sample_count'], config['batch_size'], config['embedding_dim']
    device = config['device']
    images = torch.randn(n, *config['input_shape'])
    labels = torch.randint(config['num_classes'], (n,))
    vectors = F.normalize(torch.randn(n, d, device=device), dim=1)
    names = set(config['workloads'])
    model = None
    if names & {'training', 'forward', 'backward', 'per_example_gradients', 'embedding'}:
        model = build_model(ModelConfig(config.get('model', 'lightweight_cnn'), config['num_classes'], config['input_shape'][1], config['seed'])).to(device)
    loader = make_loader(torch.utils.data.TensorDataset(images, labels), LoaderConfig(batch_size=b, num_workers=config.get('num_workers', 0), shuffle=False, seed=config['seed']))
    optimizer = torch.optim.SGD(model.parameters(), lr=.01) if model is not None else None
    batches = [(images[i:i+b].to(device), labels[i:i+b].to(device)) for i in range(0,n,b)] if model is not None else []
    prepared = []
    def mode(training=False):
        model.train(training)
    def forward():
        mode()
        with torch.no_grad():
            for x, _ in batches:
                check_deadline(); model(x)
        return n
    def train():
        mode(True)
        for x,y in batches:
            check_deadline(); optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x),y).backward(); optimizer.step()
        return n
    def prepare_backward():
        mode()
        prepared.clear()
        for x,y in batches:
            check_deadline(); prepared.append(F.cross_entropy(model(x),y))
    def backward():
        for loss in prepared:
            check_deadline(); optimizer.zero_grad(set_to_none=True); loss.backward()
        prepared.clear()
        return n
    def gradients():
        mode()
        for x,y in batches:
            for j in range(len(x)):
                check_deadline()
                torch.autograd.grad(F.cross_entropy(model(x[j:j+1]), y[j:j+1]), tuple(model.parameters()))
        return n
    def embedding():
        mode()
        # Pre-classification-head features: common registry architectures only.
        arch = config.get('model','lightweight_cnn')
        head = model.fc if arch == 'resnet18' else model.classifier[-1] if arch.startswith('mobilenet') else model[-1]
        captured = []
        handle = head.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
        try:
            with torch.no_grad():
                for x,_ in batches:
                    check_deadline(); model(x); captured.clear()
        finally:
            handle.remove()
        return n
    def loading():
        count = 0
        for x,_ in loader:
            check_deadline(); count += len(x)
        return count
    def pairwise():
        for start in range(0,n,b):
            check_deadline(); torch.mm(vectors[start:start+b], vectors.T)
        return n
    def neighbors():
        for start in range(0,n,b):
            check_deadline()
            similarity = torch.mm(vectors[start:start+b], vectors.T)
            local = torch.arange(len(similarity), device=device)
            similarity[local, local+start] = -torch.inf
            similarity.topk(config['neighbors'], dim=1)
        return n
    scores = torch.arange(n, device=device, dtype=torch.float32)
    def selection():
        check_deadline(); torch.topk(scores, max(1,n//2)); return n
    def memory():
        check_deadline(); memory_snapshot(device); return 1
    return {'training': Workload(train, description='forward, loss, backward and SGD updates on synthetic images'),
            'forward': Workload(forward, description='eval-mode forward; resident device inputs'),
            'backward': Workload(backward, prepare_backward, 'backward only; all batch forward graphs prepared outside stage timing'),
            'per_example_gradients': Workload(gradients, description='serial exact all-parameter gradients in eval mode, includes forward/loss'),
            'embedding': Workload(embedding, description='forward and pre-head activation capture; no CPU export'),
            'dataloader': Workload(loading, description='in-memory TensorDataset; no disk decode or transfer'),
            'memory': Workload(memory, description='memory snapshot overhead; process lifetime high-water RSS'),
            'pairwise_similarity': Workload(pairwise, description='chunked exact dot-product similarity; results discarded'),
            'neighbor_search': Workload(neighbors, description='chunked exact cosine top-k; includes similarity, excludes self'),
            'selection': Workload(selection, description='generic top-k primitive, not an academic pruning algorithm')}


def run_benchmarks(config, *, execute=False, workload_factory=None, clock=None, ledger_factory=None, memory_reader=None, environment_reader=None):
    """Require execute=True. Dependency injection permits software-only tests.

    Wall bound is cooperative: checked between batches/operations, not a hard
    process deadline. A single kernel/loader operation can exceed it.
    """
    validate_benchmark_config(config)
    if not execute:
        return {'status': 'dry_run', 'config': config, 'workloads': config['workloads'],
                'execution_required': True, 'note': 'No tensors, models, datasets or benchmarks executed'}
    clock = clock or time.perf_counter
    started = clock()
    def check_deadline():
        if clock() - started >= config['max_wall_seconds']:
            raise TimeoutError('Benchmark cooperative wall limit reached')
    device = resolve_device(config['device'])
    # Use the resolved ordinal consistently, including workload construction.
    config = dict(config, device=str(device), precision=config.get('precision', 'float32'))
    reproducibility = seed_everything(config['seed'])
    environment = (environment_reader or environment_info)(device)
    provenance = {'environment': environment, 'device': str(device),
                  'precision': config['precision'], 'reproducibility': reproducibility,
                  'budgets': {key: config[key] for key in ('max_wall_seconds', 'sample_count',
                      'batch_size', 'warmup_iterations', 'repetitions')},
                  'max_tensor_bytes': config.get('max_tensor_bytes', 268435456)}
    ledger = (ledger_factory or CostLedger)(device)
    memory_reader = memory_reader or memory_snapshot
    if str(device).startswith('cuda'):
        from src.compute.accounting import reset_memory_peaks
        reset_memory_peaks(device)
    results = {}
    status = 'completed'
    try:
        with ledger.measure('total'):
            with ledger.measure('method_overhead'):
                if workload_factory is None and 'dataset' in config:
                    from src.benchmarks.disk import build_disk_workloads
                    workload_factory = build_disk_workloads
                workloads = (workload_factory or _build_workloads)(config, check_deadline)
            for name in config['workloads']:
                check_deadline()
                work = workloads[name]
                result = {'description': work.description, 'repetitions': [], 'warmups_completed': 0}
                results[name] = result
                for iteration in range(config['warmup_iterations'] + config['repetitions']):
                    check_deadline()
                    warmup = iteration < config['warmup_iterations']
                    with ledger.measure('method_overhead'):
                        work.prepare()
                    check_deadline()
                    with ledger.measure(STAGE[name]):
                        count = work.step()
                    duration = ledger.records[-1].wall_seconds
                    if warmup:
                        result['warmups_completed'] += 1
                    else:
                        result['repetitions'].append({'sample_count': count, 'wall_seconds': duration,
                            'items_per_second': count/duration if duration > 0 else None,
                            'images_per_second': count/duration if duration > 0 and name in {'training', 'forward', 'backward', 'per_example_gradients', 'embedding', 'dataloader'} else None,
                            'memory': memory_reader(device)})
                    if name == 'training':
                        ledger.add_counts(optimizer_steps=math.ceil(count/config['batch_size']), processed_samples=count,
                                          forward_samples=count, backward_samples=count)
                    elif name in {'forward','embedding'}:
                        ledger.add_counts(forward_samples=count, processed_samples=count)
                    elif name == 'backward':
                        ledger.add_counts(forward_samples=count, backward_samples=count, processed_samples=count)
                    elif name == 'per_example_gradients':
                        ledger.add_counts(forward_samples=count, backward_samples=count, per_example_gradients=count, processed_samples=count)
                    check_deadline()
    except TimeoutError:
        status = 'wall_limit'
    return {'status': status, 'config': config, 'provenance': provenance, 'results': results, 'cost': ledger.to_dict(),
            'wall_limit_policy': 'cooperative checks; one operation can exceed limit',
            'memory_note': 'Process peak is lifetime, backend readings are current, unsupported backend peaks/FLOPs are null',
            'timing_note': 'Stage timing excludes prepare; total includes construction, warmups and prepare. Counts include warmups.',
            'data_source': config.get('dataset', 'synthetic by default; custom workload_factory must document real source')}
