"""Opt-in, bounded disk-image benchmarks; never cache images or device batches."""
from src.benchmarks import Workload


def build_disk_workloads(config, check_deadline):
    import torch
    import torch.nn.functional as F
    from src.data.loading import load_dataset, build_transforms, make_loader, LoaderConfig
    from src.models import ModelConfig, build_model
    from src.compute import memory_snapshot
    source = config['dataset']
    dataset = load_dataset('iwildcam', source['root'], 'train')
    if config['sample_count'] > len(dataset):
        raise ValueError('sample_count exceeds local training split')
    # Metadata/index-only subset; decode exactly when __getitem__ is called.
    transform = build_transforms('iwildcam', config['input_shape'][1])
    generator = torch.Generator().manual_seed(config['seed'])
    indices = torch.randperm(len(dataset), generator=generator)[:config['sample_count']].tolist()
    view = TransformedSubset(dataset, indices, transform)
    loader = make_loader(view, LoaderConfig(batch_size=config['batch_size'],
        num_workers=config.get('num_workers', 0), shuffle=False, seed=config['seed']))
    device = config['device']
    needed = set(config['workloads']) & {'training', 'forward', 'embedding'}
    model = build_model(ModelConfig(config.get('model', 'resnet18'), 182,
        config['input_shape'][1], config['seed'])).to(device) if needed else None
    optimizer = torch.optim.SGD(model.parameters(), lr=.01) if 'training' in needed else None

    def run(mode):
        count = 0
        if model is not None:
            model.train(mode == 'training')
        # Includes disk decode, CPU transforms and device transfer; no resident input cache.
        with torch.set_grad_enabled(mode == 'training'):
            iterator = iter(loader)
            while True:
                check_deadline()
                try:
                    images, labels = next(iterator)
                except StopIteration:
                    break
                if mode != 'dataloader':
                    images, labels = images.to(device), labels.to(device)
                    if mode == 'training':
                        optimizer.zero_grad(set_to_none=True)
                        F.cross_entropy(model(images), labels).backward()
                        optimizer.step()
                    else:
                        model(images)
                count += len(labels)
        return count

    def embedding():
        architecture = config.get('model', 'resnet18')
        head = model.fc if architecture == 'resnet18' else model.classifier[-1] if architecture.startswith('mobilenet') else model[-1]
        handle = head.register_forward_pre_hook(lambda module, args: None)
        try:
            return run('embedding')
        finally:
            handle.remove()

    description = 'local iWildCam train; includes decode, transforms, loader and transfer; OS cache uncontrolled'
    return {'training': Workload(lambda: run('training'), description=description),
            'forward': Workload(lambda: run('forward'), description=description),
            'embedding': Workload(embedding, description=description + '; pre-head hook, no feature export'),
            'dataloader': Workload(lambda: run('dataloader'), description=description + '; no device transfer'),
            'memory': Workload(lambda: (check_deadline(), memory_snapshot(device), 1)[-1], description='memory snapshot')}


class TransformedSubset:
    """Top-level class allows spawn workers; only path metadata is resident."""
    def __init__(self, source, indices, transform):
        self.source, self.indices, self.transform = source, tuple(indices), transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, target = self.source[self.indices[index]]
        return self.transform(image), target
