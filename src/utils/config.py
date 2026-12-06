"""Canonical JSON experiment configuration and identity."""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_config(config: dict) -> dict:
    required = {"experiment_id", "dataset", "model", "training", "scoring", "selection", "optimizer", "budget", "seeds", "device", "evaluation"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing configuration fields: {sorted(missing)}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", config["experiment_id"]):
        raise ValueError("experiment_id must be a safe directory identifier")
    if not isinstance(config["device"], str) or not re.fullmatch(r"cpu|mps|cuda(?::[0-9]+)?", config["device"]):
        raise ValueError("device must explicitly be cpu, mps, cuda, or cuda:N")
    dataset, model = config["dataset"], config["model"]
    for field in ("name", "root", "manifest", "train_split", "validation_split", "test_split"):
        if not dataset.get(field):
            raise ValueError(f"dataset.{field} is required")
    if dataset["name"] not in ("cifar100", "places365", "iwildcam"):
        raise ValueError("Unsupported dataset")
    splits = [dataset[k] for k in ("train_split", "validation_split", "test_split")]
    if len(set(splits)) != 3 or "test" in splits[:2] or splits[2] != "test":
        raise ValueError("Train, validation and test splits must remain isolated")
    if model.get("architecture") not in ("resnet18", "mobilenet_v3_small", "mobilenet_v3_large", "lightweight_cnn"):
        raise ValueError("Unsupported model architecture")
    if model.get("initialization") not in ("scratch", "pretrained"):
        raise ValueError("model.initialization must be scratch or pretrained")
    if model["initialization"] == "scratch" and model.get("weights") is not None:
        raise ValueError("Scratch initialization cannot specify weights")
    for value, name in [(model.get("num_classes"), "num_classes"), (model.get("input_resolution"), "input_resolution"), (config["training"].get("batch_size"), "batch_size")]:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if config["training"].get("precision") not in ("float32", "float16", "bfloat16"):
        raise ValueError("precision must be float32, float16, or bfloat16")
    if config["device"] == "mps" and config["training"]["precision"] != "float32":
        raise ValueError("MPS currently requires float32")
    if config["device"] == "cpu" and config["training"]["precision"] == "float16":
        raise ValueError("float16 requires CUDA")
    if config["optimizer"].get("name") not in ("sgd", "adam", "adamw"):
        raise ValueError("Unsupported optimizer")
    lr = config["optimizer"].get("learning_rate")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning_rate must be positive and finite")
    ratio = config["selection"].get("pruning_ratio")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 <= ratio < 1:
        raise ValueError("pruning_ratio must be in [0, 1)")
    budget = config["budget"]
    if budget.get("regime") not in ("fixed_epochs", "matched_steps", "matched_total_compute"):
        raise ValueError("Unknown comparison regime")
    for key in ("epochs", "optimizer_steps", "wall_seconds", "estimated_flops"):
        value = budget.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0):
            raise ValueError(f"budget.{key} must be positive or null")
    if not any(budget.get(k) for k in ("epochs", "optimizer_steps", "wall_seconds")):
        raise ValueError("At least one executable resource limit is required")
    if budget["regime"] == "matched_steps" and not budget.get("optimizer_steps"):
        raise ValueError("matched_steps requires optimizer_steps")
    if budget["regime"] == "matched_total_compute" and not (budget.get("wall_seconds") or budget.get("estimated_flops")):
        raise ValueError("matched_total_compute requires an explicit compute budget")
    seeds = config["seeds"]
    for key in ("split", "selection", "initialization", "training"):
        values = seeds.get(key)
        values = values if isinstance(values, list) else [values]
        if not values or any(type(v) is not int or v < 0 or v >= 2**32 for v in values):
            raise ValueError(f"seeds.{key} must contain uint32 seeds")
    if not config["evaluation"].get("metrics"):
        raise ValueError("evaluation.metrics cannot be empty")
    if dataset['train_split'] != 'train' or dataset['validation_split'] != 'tuning_validation':
        raise ValueError('CLI training requires train and tuning_validation splits')
    if model['num_classes'] < 2 or model['input_resolution'] < 8:
        raise ValueError('Model requires at least two classes and resolution >=8')
    if model['initialization'] == 'pretrained':
        supported = {'resnet18': {'DEFAULT', 'IMAGENET1K_V1'},
                     'mobilenet_v3_small': {'DEFAULT', 'IMAGENET1K_V1'},
                     'mobilenet_v3_large': {'DEFAULT', 'IMAGENET1K_V1', 'IMAGENET1K_V2'}}
        if model.get('weights') not in supported.get(model['architecture'], set()):
            raise ValueError('Pretrained initialization requires a supported explicit weights enum')
        if model['architecture'] == 'resnet18' and model['input_resolution'] <= 64:
            raise ValueError('Pretrained ResNet requires input_resolution >64')
    if config['training'].get('method') not in {'full_dataset', 'static_subset', 'dynamic'}:
        raise ValueError('Unsupported training.method')
    method = config['training']['method']
    selection = config['selection']['method']
    if method == 'full_dataset' and (selection != 'full_dataset' or ratio != 0 or config['scoring']['method'] != 'none'):
        raise ValueError('Full dataset training requires unpruned full_dataset selection and no scorer')
    if method == 'static_subset' and (selection not in {'manifest_ids', 'random'} or config['scoring']['method'] != 'none'):
        raise ValueError('Static subset training requires manifest_ids and no scorer')
    dynamic = {'infobatch', 'repb', 'orderdp'}
    if selection in dynamic:
        if method != 'dynamic' or not budget.get('epochs'):
            raise ValueError('Dynamic policies require training.method=dynamic and an epoch horizon')
        if config['training'].get('weight_normalization', 'batch_mean') != 'batch_mean':
            raise ValueError('Dynamic policies require batch_mean weighting')
        options = config['selection'].get('options', {})
        allowed_dynamic = {'infobatch': {'delta'}, 'repb': {'window_size'},
                           'orderdp': {'random_len_ratio', 'top_q_ratio'}}
        if set(options) - allowed_dynamic[selection]:
            raise ValueError('Unsupported dynamic strategy options')
        if selection in {'infobatch', 'repb'} and ratio > .9:
            raise ValueError('InfoBatch/RePB prune_ratio must not exceed 0.9')
        if selection == 'infobatch' and not 0 <= options.get('delta', .875) <= 1:
            raise ValueError('InfoBatch delta must lie in [0,1]')
        if selection == 'repb' and (type(options.get('window_size', 128)) is not int or options.get('window_size', 128) < 1):
            raise ValueError('RePB window_size must be a positive integer')
        if selection == 'orderdp':
            candidate, retained = options.get('random_len_ratio', .8), options.get('top_q_ratio', .625)
            if not 0 < candidate <= 1 or not 0 < retained <= 1 or not math.isclose(1-ratio, candidate*retained):
                raise ValueError('OrderDP pruning_ratio must agree with 1 - random_len_ratio * top_q_ratio')
    if dataset['name'] == 'iwildcam' and model['num_classes'] != 182:
        raise ValueError('Official WILDS iWildCam uses 182 classifier outputs; observed classes may be fewer')
    if selection == 'manifest_ids' and not config['selection'].get('options', {}).get('path'):
        raise ValueError('manifest_ids requires an artifact path')
    schedule = config.get('scheduler', {'name': 'none', 'unit': 'epoch'})
    name, unit, options = schedule.get('name'), schedule.get('unit', 'epoch'), schedule.get('options', {})
    if name not in {'none', 'step', 'cosine', 'plateau'} or unit not in {'epoch', 'step', 'validation'}:
        raise ValueError('Unsupported scheduler name or unit')
    if (name == 'plateau') != (unit == 'validation'):
        raise ValueError('Only plateau scheduler uses validation units')
    allowed = {'none': set(), 'step': {'step_size', 'gamma'}, 'cosine': {'T_max', 'eta_min'},
               'plateau': {'mode', 'factor', 'patience', 'threshold', 'threshold_mode', 'cooldown', 'min_lr', 'eps'}}
    if set(options) - allowed[name]:
        raise ValueError('Unsupported scheduler options')
    for key in ('step_size', 'T_max'):
        if (name == 'step' and key == 'step_size') or (name == 'cosine' and key == 'T_max'):
            if type(options.get(key)) is not int or options[key] <= 0:
                raise ValueError(f'Scheduler {key} must be a positive integer')
    for key in ('gamma', 'eta_min', 'factor', 'threshold', 'min_lr', 'eps'):
        if key in options and (isinstance(options[key], bool) or not isinstance(options[key], (int, float)) or not math.isfinite(options[key]) or options[key] < 0):
            raise ValueError(f'Scheduler {key} must be finite and nonnegative')
    if 'factor' in options and not 0 < options['factor'] < 1:
        raise ValueError('Plateau factor must be in (0,1)')
    for key in ('patience', 'cooldown'):
        if key in options and (type(options[key]) is not int or options[key] < 0):
            raise ValueError(f'Scheduler {key} must be a nonnegative integer')
    if options.get('mode', 'min') != 'min' or options.get('threshold_mode', 'rel') not in {'rel', 'abs'}:
        raise ValueError('Validation scheduler must minimize loss using rel or abs thresholds')
    if config['training'].get('sample_observations'):
        raise ValueError('CLI observations require a bounded custom sink; use Trainer directly')
    for key in ('epochs', 'optimizer_steps'):
        if budget.get(key) is not None and type(budget[key]) is not int:
            raise ValueError(f'budget.{key} must be an integer')
    if budget['regime'] == 'fixed_epochs' and not budget.get('epochs'):
        raise ValueError('fixed_epochs requires epochs')
    for key in ('split', 'selection'):
        if type(seeds[key]) is not int:
            raise ValueError(f'seeds.{key} must be a scalar seed')
    pairs = [seeds[k] if isinstance(seeds[k], list) else [seeds[k]] for k in ('initialization', 'training')]
    if len(pairs[0]) != len(pairs[1]):
        raise ValueError('Initialization and training seeds must be paired')
    metrics = {'top1', 'top5', 'macro_precision', 'macro_recall', 'macro_f1', 'cross_entropy', 'per_class_accuracy', 'per_class_precision', 'per_class_recall', 'per_class_f1', 'macro_f1_observed_union', 'confusion_matrix'}
    requested = config['evaluation']['metrics']
    if not isinstance(requested, list) or any(m not in metrics for m in requested):
        raise ValueError('Unsupported evaluation metrics')
    canonical_json(config)
    return config


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as stream:
        return validate_config(json.load(stream))


def resolve_config_paths(config, base_dir=None):
    """Resolve paths on a copy; preserve original config for experiment identity.

    Relative paths retain CWD semantics unless base_dir is supplied.
    """
    import copy
    import os
    resolved = copy.deepcopy(config)
    base = Path(base_dir).expanduser().resolve() if base_dir is not None else Path.cwd()
    fields = [(resolved["dataset"], "root"), (resolved["dataset"], "manifest"), (resolved, "results_root")]
    if resolved.get("selection", {}).get("method") == "manifest_ids":
        fields.append((resolved["selection"].get("options", {}), "path"))
    for mapping, key in fields:
        if mapping.get(key):
            expanded = os.path.expandvars(str(mapping[key]))
            if re.search(r'\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[^}]+\})', expanded):
                raise ValueError(f'Unresolved environment variable in {key}: {mapping[key]}')
            path = Path(expanded).expanduser()
            mapping[key] = str((base / path).resolve() if not path.is_absolute() else path.resolve())
    return resolved
