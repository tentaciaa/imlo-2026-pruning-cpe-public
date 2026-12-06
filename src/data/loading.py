"""Lazy torchvision acquisition and indexed image loading; no implicit downloads."""
from dataclasses import dataclass
from pathlib import Path
import random
from .manifest import SampleRecord, sample_id


def load_dataset(name, root, split='train', *, download=False, allow_download=False):
    if download and not allow_download:
        raise PermissionError('acquisition requires download=True and allow_download=True')
    if name == 'iwildcam':
        if download:
            raise PermissionError('iWildCam acquisition is a separate explicit archive operation')
        from .iwildcam import IWildCamDataset
        return IWildCamDataset(root, split)
    if name not in {'cifar100', 'places365'}:
        raise ValueError('unsupported dataset')
    if split not in ({'train', 'test'} if name == 'cifar100' else {'train', 'val'}):
        raise ValueError('unsupported official source split')
    from torchvision.datasets import CIFAR100, Places365
    if name == 'cifar100':
        return CIFAR100(root=str(root), train=split == 'train', download=download)
    dataset = Places365(root=str(root), split=f'{split}-standard' if split == 'train' else 'val',
                        small=True, download=download)
    if not Path(dataset.images_dir).is_dir():
        raise FileNotFoundError(f'Places365 image directory missing: {dataset.images_dir}')
    return dataset


def records_from_dataset(dataset, name, source_split, version='official-v1'):
    if name == 'iwildcam':
        return dataset.records()
    targets = dataset.targets
    paths = getattr(dataset, 'imgs', None)
    root = Path(getattr(dataset, 'root', '.')).resolve()
    records = []
    for i, target in enumerate(targets):
        relative = None
        if paths is not None:
            path = Path(paths[i][0]).resolve()
            relative = str(path.relative_to(root))
        records.append(SampleRecord(sample_id(name, version, source_split, i), i,
                                    int(target), source_split, relative))
    return tuple(records)


class IndexedDataset:
    """Retain one source dataset; subset only source indices and IDs."""
    def __init__(self, source, records, indices=None, transform=None, weights=None):
        self.source, self.records, self.transform = source, tuple(records), transform
        self.indices = tuple(range(len(self.records))) if indices is None else tuple(indices)
        if len(set(self.indices)) != len(self.indices) or any(i < 0 or i >= len(self.records) for i in self.indices):
            raise ValueError('invalid subset indices')
        self.weights = None if weights is None else tuple(float(w) for w in weights)
        if self.weights is not None:
            import math
            if len(self.weights) != len(self.indices) or any(not math.isfinite(w) or w < 0 for w in self.weights):
                raise ValueError('weights must be finite nonnegative and aligned')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        r = self.records[self.indices[index]]
        image, target = self.source[r.original_index]
        if int(target) != r.target:
            raise ValueError('source label differs from manifest')
        if self.transform:
            image = self.transform(image)
        result = {'image': image, 'target': r.target, 'sample_id': r.sample_id,
                  'original_index': r.original_index}
        if hasattr(self.source, 'metadata_at'):
            result['metadata'] = self.source.metadata_at(r.original_index)
        if self.weights is not None:
            result['weight'] = self.weights[index]
        return result


def build_transforms(dataset, resolution=None, training=False, augment=True, normalize=True):
    from torchvision import transforms as T
    if dataset not in {'cifar100', 'places365', 'iwildcam'}:
        raise ValueError('unsupported dataset')
    resolution = resolution or (32 if dataset == 'cifar100' else 224)
    if resolution <= 0:
        raise ValueError('resolution must be positive')
    ops = []
    if training and augment:
        if dataset == 'cifar100' and resolution != 32:
            ops += [T.Resize((resolution, resolution))]
        ops += [T.RandomCrop(resolution, padding=4), T.RandomHorizontalFlip()] if dataset == 'cifar100' else [T.RandomResizedCrop(resolution), T.RandomHorizontalFlip()]
    else:
        ops += [T.Resize((resolution, resolution))]
    ops += [T.ToTensor()]
    if normalize:
        mean, std = ((.5071, .4867, .4408), (.2675, .2565, .2761)) if dataset == 'cifar100' else ((.485, .456, .406), (.229, .224, .225))
        ops += [T.Normalize(mean, std)]
    return T.Compose(ops)


@dataclass(frozen=True)
class LoaderConfig:
    batch_size: int = 128
    num_workers: int = 0
    shuffle: bool = True
    drop_last: bool = False
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: int = 2
    seed: int = 0

    def __post_init__(self):
        if self.batch_size < 1 or self.num_workers < 0 or self.prefetch_factor < 1:
            raise ValueError('invalid DataLoader configuration')
        if self.persistent_workers and not self.num_workers:
            raise ValueError('persistent workers require num_workers > 0')


def _seed_worker(worker_id):
    import torch
    import numpy as np
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, config=LoaderConfig(), *, sampler=None):
    import torch
    kwargs = dict(batch_size=config.batch_size, num_workers=config.num_workers,
                  shuffle=config.shuffle if sampler is None else False, sampler=sampler,
                  drop_last=config.drop_last, pin_memory=config.pin_memory,
                  generator=torch.Generator().manual_seed(config.seed), worker_init_fn=_seed_worker)
    if config.num_workers:
        kwargs.update(persistent_workers=config.persistent_workers, prefetch_factor=config.prefetch_factor)
    return torch.utils.data.DataLoader(dataset, **kwargs)


def loader_factory(dataset, config=LoaderConfig()):
    """Epoch/selection adapter; selections cannot escape the eligible pool.

    Probabilities, when supplied, define replacement sampling for one eligible
    subset-length epoch. They do not imply automatic inverse weighting: methods
    must explicitly supply their scientifically intended loss weights.
    """
    from dataclasses import replace
    lookup = {dataset.records[i].sample_id: i for i in dataset.indices}
    if len(lookup) != len(dataset.indices):
        raise ValueError('duplicate eligible sample IDs')
    def factory(epoch, selection=None):
        import torch
        if selection is None:
            view, sampler = dataset, None
        else:
            ids = tuple(selection.sample_ids)
            if len(set(ids)) != len(ids) or any(sid not in lookup for sid in ids):
                raise ValueError('selection must contain unique eligible IDs')
            view = IndexedDataset(dataset.source, dataset.records, [lookup[sid] for sid in ids],
                                  dataset.transform, selection.weights)
            probabilities = getattr(selection, 'probabilities', None)
            sampler = None
            if probabilities is not None:
                import math
                if len(probabilities) != len(ids) or any(not math.isfinite(p) or p <= 0 for p in probabilities):
                    raise ValueError('sampling probabilities must be positive and aligned')
                sampler = torch.utils.data.WeightedRandomSampler(probabilities, len(ids), replacement=True,
                           generator=torch.Generator().manual_seed(config.seed + epoch))
        return make_loader(view, replace(config, seed=config.seed + epoch), sampler=sampler)
    return factory


def prepare_manifest(name, root, *, seed=0, validation_count=5000,
                     selection_validation_count=0, training_count=None,
                     expected_sha256=None):
    """Inspect already-local sources only; official held-out pools stay isolated.

    Places365's official validation is reserved as final test; development
    validation is carved from official training. No official Places test labels
    are available. training_count is the experiment's unpruned eligible pool.
    """
    if name == 'iwildcam':
        from .iwildcam import prepare_iwildcam_manifest
        if selection_validation_count:
            raise ValueError('iWildCam official validation cannot be repartitioned for selection')
        if expected_sha256:
            from .manifest import verify_files
            verify_files(root, expected_sha256)
        return prepare_iwildcam_manifest(root, seed=seed, training_count=training_count, validation_count=validation_count)
    from .manifest import DatasetManifest, verify_files
    from .splits import stratified_split, stratified_indices
    if expected_sha256 is not None:
        verify_files(root, expected_sha256)
    train = load_dataset(name, root, 'train')
    heldout_split = 'test' if name == 'cifar100' else 'val'
    heldout = load_dataset(name, root, heldout_split)
    if name == 'places365':
        # Upstream verifies category/file-list MD5s, but not extracted images.
        # Fail closed for incomplete manually mounted/extracted image trees.
        for source in (train, heldout):
            for path, target in source.imgs:
                if target is None or not Path(path).is_file():
                    raise ValueError(f'missing image or unavailable target: {path}')
    records = records_from_dataset(train, name, 'train')
    test_records = records_from_dataset(heldout, name, heldout_split)
    expected = (50000, 10000) if name == 'cifar100' else (1803460, 36500)
    if (len(records), len(test_records)) != expected:
        raise ValueError('official dataset counts do not match expected source version')
    split_indices = stratified_split(train.targets, validation_count, seed, selection_validation_count)
    eligible = stratified_indices(train.targets, training_count, seed + 2, split_indices['train'])
    split_indices['train'] = eligible
    splits = {name_: tuple(records[i].sample_id for i in indices) for name_, indices in split_indices.items()}
    splits['test'] = tuple(r.sample_id for r in test_records)
    return DatasetManifest(name, 'official-v1', records + test_records, splits,
                           {'split_seed': seed, 'eligible_training_count': len(eligible),
                            'final_test_source': heldout_split,
                            'integrity': ('trusted-sha256-supplied-files' if expected_sha256 else
                                          'official-batch-md5' if name == 'cifar100' else
                                          'official-metadata-md5-and-image-existence'),
                            'expected_sha256': dict(expected_sha256 or {}),
                            'image_content_hashes_verified': False,
                            'full_dataset_training': 'entire eligible train split without pruning'})


def dataset_from_manifest(manifest, root, split='train', transform=None):
    """Open a manifest split with original-source index alignment, no acquisition."""
    manifest.validate()
    if split not in manifest.splits:
        raise ValueError('unknown manifest split')
    ids = set(manifest.splits[split])
    selected = tuple(r for r in manifest.records if r.sample_id in ids)
    source_splits = {r.source_split for r in selected}
    if len(source_splits) != 1:
        raise ValueError('loader split must have exactly one official source pool')
    expected_hashes = manifest.metadata.get('expected_sha256')
    if expected_hashes:
        from .manifest import verify_files
        verify_files(root, expected_hashes)
    source = load_dataset(manifest.dataset, root, source_splits.pop())
    if any(r.original_index >= len(source) for r in selected):
        raise ValueError('manifest index exceeds source dataset')
    source_root = Path(getattr(source, 'root', root)).resolve()
    paths = getattr(source, 'imgs', None)
    source_records = source.records() if manifest.dataset == 'iwildcam' else None
    for record in selected:
        if source_records is not None and source_records[record.original_index] != record:
            raise ValueError('official iWildCam identity/order differs from manifest')
        if int(source.targets[record.original_index]) != record.target:
            raise ValueError('source target/order differs from manifest')
        if paths is not None:
            actual = Path(paths[record.original_index][0]).resolve()
            if not actual.is_relative_to(source_root) or str(actual.relative_to(source_root)) != record.relative_path:
                raise ValueError('source path/order differs from manifest')
            if not actual.is_file():
                raise FileNotFoundError(actual)
    return IndexedDataset(source, selected, transform=transform)
