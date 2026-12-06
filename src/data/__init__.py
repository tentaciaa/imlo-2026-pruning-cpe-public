"""Dataset acquisition, immutable source identities and indexed data views."""
from .manifest import DatasetManifest, SampleRecord, sample_id, verify_files
from .splits import class_distribution, stratified_indices, stratified_split, cifar100_splits
from .loading import (IndexedDataset, LoaderConfig, build_transforms, load_dataset,
                      make_loader, records_from_dataset, loader_factory)

__all__ = ['DatasetManifest', 'SampleRecord', 'sample_id', 'verify_files',
           'class_distribution', 'stratified_indices', 'stratified_split', 'cifar100_splits',
           'IndexedDataset', 'LoaderConfig', 'build_transforms', 'load_dataset',
           'make_loader', 'records_from_dataset', 'loader_factory']
from .loading import prepare_manifest
__all__.append('prepare_manifest')
from .loading import dataset_from_manifest
__all__.append('dataset_from_manifest')

from .iwildcam import IWildCamDataset, prepare_iwildcam_manifest, resolve_iwildcam_root
__all__ += ['IWildCamDataset', 'prepare_iwildcam_manifest', 'resolve_iwildcam_root']
from .iwildcam import add_iwildcam_test_split
__all__.append('add_iwildcam_test_split')
