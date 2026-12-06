"""Explicit hardware selection and local reproducibility metadata; never fall back."""
import importlib.metadata
import os
import platform
import random
import re
import subprocess
import sys
from pathlib import Path


def resolve_device(name):
    import torch
    name = str(name)
    if not re.fullmatch(r"cpu|mps|cuda(?::[0-9]+)?", name):
        raise ValueError("Select cpu, mps, cuda, or cuda:N explicitly")
    if name == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise RuntimeError("Disable PYTORCH_ENABLE_MPS_FALLBACK before measured MPS execution")
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable in this process; explicitly choose CPU or fix device access")
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; install a CUDA-enabled PyTorch build and verify the NVIDIA driver")
        index = int(name.split(":")[1]) if ":" in name else torch.cuda.current_device()
        count = torch.cuda.device_count()
        if index >= count:
            raise ValueError(f"CUDA index {index} outside visible device range [0, {count})")
        return torch.device("cuda", index)
    return torch.device(name)


def validate_precision(device, precision):
    """Validate runtime AMP support without silently changing requested precision."""
    import torch
    device = resolve_device(device)
    if precision not in ("float32", "float16", "bfloat16"):
        raise ValueError("precision must be float32, float16, or bfloat16")
    if device.type == "mps" and precision != "float32":
        raise ValueError("MPS requires float32")
    if device.type == "cpu" and precision == "float16":
        raise ValueError("float16 requires CUDA")
    if device.type == "cuda" and precision == "bfloat16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError(f"CUDA bfloat16 requires native hardware support on {device}")
    return device


def synchronize(device):
    import torch
    device = torch.device(device)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _nvidia_inventory():
    """Optional local driver inventory; UUID matches tolerate CUDA_VISIBLE_DEVICES remapping."""
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5, check=True).stdout
        return [dict(zip(("uuid", "name", "driver_version"), [v.strip() for v in line.split(",", 2)]))
                for line in output.splitlines() if len(line.split(",", 2)) == 3]
    except (OSError, subprocess.SubprocessError):
        return []


def _host_hardware():
    """Local CPU/SoC and RAM details where the OS exposes them."""
    info = {"processor": platform.processor(), "logical_cpu_count": os.cpu_count(), "machine": platform.machine()}
    if platform.system() == "Darwin":
        for key, target in (("machdep.cpu.brand_string", "cpu_model"), ("hw.model", "hardware_model"), ("hw.memsize", "physical_memory_bytes")):
            try:
                value = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=2, check=True).stdout.strip()
                info[target] = int(value) if target == "physical_memory_bytes" else value
            except (OSError, ValueError, subprocess.SubprocessError):
                info[target] = None
    elif platform.system() == "Linux":
        try:
            lines = Path("/proc/cpuinfo").read_text().splitlines()
            info["cpu_model"] = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), None)
            info["physical_memory_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (OSError, ValueError):
            pass
    return info


def environment_info(device=None):
    import torch
    names = ("torch", "torchvision", "numpy", "scipy", "pandas", "matplotlib", "pytest")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    from .config import file_hash, content_hash
    repo = Path(__file__).resolve().parents[2]
    dependency_files = {name: file_hash(repo / name) for name in ("requirements.txt", "requirements-lock.txt") if (repo / name).is_file()}
    hardware = dict(_host_hardware(), host_id=content_hash({"hostname": platform.node()}))
    result = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "machine": platform.machine(), "hardware": hardware, "dependencies": versions,
              "dependency_files_sha256": dependency_files, "torch_version": str(torch.__version__),
              "torch_git_version": torch.version.git_version, "torch_build_config": torch.__config__.show(),
              "cuda_runtime_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
              "mps_built": torch.backends.mps.is_built(), "mps_available": torch.backends.mps.is_available(),
              "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
              "cuda_available": torch.cuda.is_available(),
              "execution_conditions": {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                  "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
                  "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                  "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                  "float32_matmul_precision": torch.get_float32_matmul_precision(),
                  "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
                  "environment": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")}}}
    if result["cuda_available"]:
        inventory = _nvidia_inventory()
        result["nvidia_inventory"] = inventory
        result["cuda_devices"] = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            uuid = str(getattr(props, "uuid", "")) or None
            match = next((row for row in inventory if row["uuid"] == uuid), None)
            result["cuda_devices"].append({"index": index, "name": props.name, "uuid": uuid,
                "total_memory_bytes": props.total_memory, "compute_capability": [props.major, props.minor],
                "multiprocessor_count": props.multi_processor_count,
                "driver_version": match["driver_version"] if match else None})
    if device is not None:
        selected = resolve_device(device)
        result["selected_device"] = str(selected)
        result["selected_hardware"] = (result["cuda_devices"][selected.index] if selected.type == "cuda" else hardware)
    return result


def comparison_fingerprint(config, environment):
    """Machine-scoped timing identity, separate from scientific protocol/manifest identity.

    Absolute file locations and process-local CUDA ordinals do not identify hardware.
    Host hash is conservative (host renames split groups); UUID further isolates GPUs.
    """
    from .config import content_hash
    hardware = dict(environment.get("selected_hardware", environment.get("hardware", {})))
    if hardware.get("uuid"):
        hardware.pop("index", None)
    conditions = dict(environment.get("execution_conditions", {}))
    conditions["environment"] = dict(conditions.get("environment", {}))
    conditions["environment"].pop("CUDA_VISIBLE_DEVICES", None)
    return content_hash({"schema": 1, "host": environment.get("hardware", {}).get("host_id"),
        "hardware": hardware, "platform": environment.get("platform"), "python": environment.get("python"),
        "dependencies": environment.get("dependencies"), "cuda": environment.get("cuda_runtime_version"),
        "cudnn": environment.get("cudnn_version"), "build": environment.get("torch_build_config"),
        "nvidia_driver_versions": sorted({row["driver_version"] for row in environment.get("nvidia_inventory", [])}),
        "device_type": str(config["device"]).split(":")[0], "precision": config["training"]["precision"],
        "loader": {k: config["dataset"].get(k) for k in ("num_workers", "pin_memory")}, "conditions": conditions})


def seed_everything(seed, deterministic=True):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    return {"seed": seed, "deterministic_algorithms": deterministic,
            "pythonhashseed_at_startup": os.environ.get("PYTHONHASHSEED"),
            "note": "Reproducibility is scoped to the recorded platform, versions and supported deterministic operations."}


def seed_worker(worker_id):
    import numpy as np
    import torch
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
