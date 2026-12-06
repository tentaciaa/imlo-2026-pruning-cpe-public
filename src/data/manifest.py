"""Portable sample identity, split membership and source-integrity records."""
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    original_index: int
    target: int
    source_split: str
    relative_path: str | None = None
    ancestry_id: str | None = None


def sample_id(dataset: str, version: str, source_split: str, original_index: int) -> str:
    """Identity depends on original source position, never experiment membership."""
    if original_index < 0:
        raise ValueError('original_index must be nonnegative')
    return f'{dataset}:{version}:{source_split}:{original_index}'


@dataclass
class DatasetManifest:
    dataset: str
    version: str
    records: tuple[SampleRecord, ...]
    splits: Mapping[str, tuple[str, ...]]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.records = tuple(self.records)
        self.splits = {k: tuple(v) for k, v in self.splits.items()}
        self.validate()

    def validate(self):
        allowed = {'train', 'validation', 'tuning_validation', 'selection_validation', 'id_validation', 'id_test', 'test'}
        if any(name not in allowed for name in self.splits):
            raise ValueError('noncanonical split name')
        lookup = {r.sample_id: r for r in self.records}
        if len(lookup) != len(self.records):
            raise ValueError('duplicate sample IDs')
        official = self.dataset in {'cifar100', 'places365'}
        heldout = 'val' if self.dataset == 'places365' else 'test'
        classes = 365 if self.dataset == 'places365' else 100
        physical_records = set()
        path_records = set()
        for r in self.records:
            if type(r.original_index) is not int or type(r.target) is not int or r.original_index < 0 or r.target < 0:
                raise ValueError('invalid source index or target')
            physical = (r.source_split, r.original_index)
            if physical in physical_records:
                raise ValueError('duplicate physical source identity')
            physical_records.add(physical)
            if r.relative_path is not None:
                path = Path(r.relative_path)
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError('invalid relative image path')
                normalized = str(path)
                if normalized in path_records:
                    raise ValueError('duplicate physical image path')
                path_records.add(normalized)
            if official:
                if r.source_split not in {'train', heldout} or r.target >= classes:
                    raise ValueError('invalid official source split or class')
                if r.sample_id != sample_id(self.dataset, self.version, r.source_split, r.original_index):
                    raise ValueError('sample ID differs from immutable official source identity')
                maximum = (50000 if r.source_split == 'train' else 10000) if self.dataset == 'cifar100' else (1803460 if r.source_split == 'train' else 36500)
                if r.original_index >= maximum:
                    raise ValueError('official original index out of range')
        seen, ancestry = set(), {}
        for name, ids in self.splits.items():
            if len(set(ids)) != len(ids):
                raise ValueError('duplicate split membership')
            for sid in ids:
                if sid not in lookup:
                    raise ValueError(f'unknown sample ID: {sid}')
                if sid in seen:
                    raise ValueError('sample leakage across splits')
                seen.add(sid)
                r = lookup[sid]
                group = r.ancestry_id or sid
                if group in ancestry and ancestry[group] != name:
                    raise ValueError('duplicate ancestry leakage across splits')
                ancestry[group] = name
                if official and ((r.source_split == heldout) != (name == 'test')):
                    raise ValueError('official held-out source belongs exclusively to final test')
                if self.dataset == 'iwildcam':
                    mapping = {'train': {'train', 'selection_validation'}, 'val': {'tuning_validation', 'validation'}, 'id_val': {'id_validation'}, 'test': {'test'}, 'id_test': {'id_test'}}
                    if r.source_split not in mapping or name not in mapping[r.source_split] or r.target >= 182:
                        raise ValueError('invalid official iWildCam split or class')
                if not official and r.source_split == 'test' and name != 'test':
                    raise ValueError('official test samples must remain in test')

    def to_dict(self):
        self.validate()
        return {'schema_version': 1, 'dataset': self.dataset, 'version': self.version,
                'records': [asdict(r) for r in self.records],
                'splits': {k: list(v) for k, v in self.splits.items()}, 'metadata': self.metadata}

    @property
    def manifest_hash(self):
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as f:
            json.dump(self.to_dict(), f, sort_keys=True, indent=2, allow_nan=False)

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text())
        if obj.pop('schema_version') != 1:
            raise ValueError('unsupported manifest schema')
        obj['records'] = tuple(SampleRecord(**r) for r in obj['records'])
        return cls(**obj)


def verify_files(root, expected_sha256):
    """Hash on-disk files against an independently supplied trusted checksum map."""
    root = Path(root).resolve()
    for relative, expected in expected_sha256.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('checksum path escapes dataset root')
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f'integrity mismatch: {relative}')
    return True
