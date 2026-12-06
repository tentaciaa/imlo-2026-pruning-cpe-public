"""Disk-only iWildCam-WILDS 2.0, following the official WILDS CSV schema.

Reference: wilds/datasets/iwildcam_dataset.py in p-lambda/wilds.
Labels are already official contiguous class IDs; never remap a subset's labels.
The verified v2 archive has 182 classes (0..181), matching upstream max(y)+1;
the upstream docstring's 186-class statement is stale.
"""
import csv
from datetime import datetime
from pathlib import Path

from .manifest import DatasetManifest, SampleRecord, sample_id
from .splits import stratified_indices

OFFICIAL_SPLITS = {'train': 0, 'val': 1, 'test': 2, 'id_val': 3, 'id_test': 4}
VERSION = '2.0'
NUM_CLASSES = 182


def resolve_iwildcam_root(root):
    root = Path(root).resolve()
    if not (root / 'metadata.csv').is_file():
        root = root / 'iwildcam_v2.0'
    if not (root / 'metadata.csv').is_file():
        raise FileNotFoundError(f'local iWildCam-WILDS 2.0 metadata.csv missing: {root}')
    return root


class IWildCamDataset:
    """Read metadata eagerly, decode only the requested image, never download.

    ``original_indices`` retain the global CSV row position. ``count`` produces
    a reproducible label-stratified subset of the requested official split.
    Metadata is accessible without loading image pixels through metadata_at().
    """
    num_classes = NUM_CLASSES
    version = VERSION
    split_dict = OFFICIAL_SPLITS

    def __init__(self, root, split='train', *, resolution=None, count=None, seed=0):
        if split not in OFFICIAL_SPLITS:
            raise ValueError('unsupported official iWildCam split')
        if resolution is not None and (type(resolution) is not int or resolution <= 0):
            raise ValueError('resolution must be a positive integer')
        self.root = resolve_iwildcam_root(root)
        self.split, self.resolution = split, resolution
        required = {'filename', 'y', 'split', 'location_remapped', 'sequence_remapped', 'datetime'}
        rows = []
        with (self.root / 'metadata.csv').open(newline='') as f:
            reader = csv.DictReader(f)
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError('metadata.csv does not have the official WILDS 2.0 schema')
            for index, row in enumerate(reader):
                if row['split'] not in OFFICIAL_SPLITS:
                    raise ValueError('unknown official metadata split')
                # Test rows are skipped without parsing labels or inspecting images.
                if row['split'] != split:
                    continue
                target = int(row['y'])
                path = Path(row['filename'])
                if path.is_absolute() or '..' in path.parts or not path.parts:
                    raise ValueError('unsafe image filename')
                if not 0 <= target < NUM_CLASSES:
                    raise ValueError('official iWildCam class ID outside [0, 182)')
                location, sequence = int(row['location_remapped']), int(row['sequence_remapped'])
                if location < 0 or sequence < 0:
                    raise ValueError('negative camera or sequence ID')
                timestamp = datetime.strptime(row['datetime'], '%Y-%m-%d %H:%M:%S.%f')
                rows.append((index, str(path), target, location, sequence, row['datetime'], timestamp))
        chosen = stratified_indices([r[2] for r in rows], count, seed)
        self.rows = tuple(rows[i] for i in chosen)
        self.original_indices = tuple(r[0] for r in self.rows)
        self.targets = tuple(r[2] for r in self.rows)
        self.imgs = tuple((str(self.root / 'train' / r[1]), r[2]) for r in self.rows)
        if len(set(r[1] for r in self.rows)) != len(self.rows):
            raise ValueError('duplicate image filenames within official split')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image
        path = Path(self.imgs[index][0]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('image path escapes dataset root')
        with Image.open(path) as image:
            image = image.convert('RGB')
            if self.resolution is not None:
                image = image.resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
        return image, self.targets[index]

    def metadata_at(self, index):
        row, filename, target, location, sequence, timestamp, dt = self.rows[index]
        return {'original_index': row, 'filename': filename, 'target': target,
                'split': self.split, 'camera_id': location, 'location': location,
                'sequence_id': sequence, 'sequence': sequence, 'timestamp': timestamp,
                **{key: getattr(dt, key) for key in ('year', 'month', 'day', 'hour', 'minute', 'second')}}

    def records(self):
        # Source index remains local to the intact official split for IndexedDataset.
        # The stable sample ID encodes the global metadata row instead.
        return tuple(SampleRecord(sample_id('iwildcam', VERSION, self.split, r[0]), i,
                                  r[2], self.split, str(Path('train') / r[1]))
                     for i, r in enumerate(self.rows))


def prepare_iwildcam_manifest(root, *, seed=0, training_count=None, validation_count=None):
    """Prepare development pools only. Never access official test or id_test.

    OOD validation uses official val; ID validation remains separately named.
    Subsets preserve official source row IDs and class labels.
    """
    records, splits, metadata = [], {}, {}
    for source_split, canonical in [('train', 'train'), ('val', 'tuning_validation'), ('id_val', 'id_validation')]:
        source = IWildCamDataset(root, source_split)
        pool = source.records()
        count = training_count if source_split == 'train' else validation_count
        indices = stratified_indices(source.targets, count, seed)
        records.extend(pool)
        splits[canonical] = tuple(pool[i].sample_id for i in indices)
        metadata[source_split] = {r.sample_id: source.metadata_at(i) for i, r in enumerate(pool)}
    return DatasetManifest('iwildcam', VERSION, tuple(records), splits,
                           {'split_seed': seed, 'num_classes': NUM_CLASSES,
                            'official_split_ids': OFFICIAL_SPLITS, 'sample_metadata': metadata,
                            'integrity': 'official-schema-validation-only',
                            'image_content_hashes_verified': False,
                            'official_tests_opened': False})


def add_iwildcam_test_split(manifest, root, split='test'):
    """Explicit final-evaluation opt-in; no images are decoded by this operation."""
    if manifest.dataset != 'iwildcam' or split not in {'test', 'id_test'}:
        raise ValueError('requires iWildCam and an official final test split')
    if split in manifest.splits:
        return manifest
    source = IWildCamDataset(root, split)
    records = source.records()
    return DatasetManifest(manifest.dataset, manifest.version, manifest.records + records,
                           {**manifest.splits, split: tuple(r.sample_id for r in records)},
                           {**manifest.metadata, 'official_tests_opened': True})
