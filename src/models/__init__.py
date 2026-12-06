"""Lazy model registry. Construction never downloads weights without explicit consent."""
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

@dataclass(frozen=True)
class ModelConfig:
    architecture: str = 'resnet18'
    num_classes: int = 100
    input_resolution: int = 32
    seed: int = 0
    pretrained_weights: str | None = None

    def __post_init__(self):
        if self.num_classes < 2 or self.input_resolution < 8:
            raise ValueError('Invalid class count or input resolution')

_REGISTRY = {}
def register_model(name, builder):
    if name in _REGISTRY:
        raise ValueError(f'Model already registered: {name}')
    _REGISTRY[name] = builder

def available_models():
    return tuple(sorted(_REGISTRY))

def _torchvision_builder(config, allow_weight_download):
    import torch
    from torchvision import models
    name = config.architecture
    enum = models.get_model_weights(name)
    weights = None if config.pretrained_weights is None else (enum.DEFAULT if config.pretrained_weights == 'DEFAULT' else enum[config.pretrained_weights])
    if weights is not None and not allow_weight_download:
        cached = Path(torch.hub.get_dir()) / 'checkpoints' / Path(urlparse(weights.url).path).name
        if not cached.is_file():
            raise PermissionError('Pretrained weights are not cached; downloads require explicit authorization')
    model = models.get_model(name, weights=weights)
    if name == 'resnet18':
        model.fc = torch.nn.Linear(model.fc.in_features, config.num_classes)
        if config.input_resolution <= 64:
            if weights is not None:
                raise ValueError('Pretrained ResNet requires the standard stem and input resolution >64')
            model.conv1 = torch.nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
            model.maxpool = torch.nn.Identity()
    else:
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, config.num_classes)
    return model

def _tiny(config, allow_weight_download):
    import torch.nn as nn
    if config.pretrained_weights is not None:
        raise ValueError('Lightweight CNN has no pretrained weights')
    return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, config.num_classes))

for _name in ('resnet18', 'mobilenet_v3_small', 'mobilenet_v3_large'):
    register_model(_name, _torchvision_builder)
register_model('lightweight_cnn', _tiny)

def build_model(config: ModelConfig, *, allow_weight_download=False):
    import torch
    if config.architecture not in _REGISTRY:
        raise ValueError(f'Unknown architecture: {config.architecture}')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = _REGISTRY[config.architecture](config, allow_weight_download)
    model.input_resolution = config.input_resolution
    return model
