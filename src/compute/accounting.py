"""Synchronized stage timing with explicit estimate and cache provenance."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
import platform
import resource
import time
from src.utils.device import synchronize

STAGES = {"dataset_preprocessing", "scorer_warmup", "forward", "backward", "per_example_gradients",
          "metric_computation", "embedding_extraction", "graph_construction", "subset_selection",
          "final_training", "validation", "evaluation", "data_loading", "transfer", "method_overhead",
          "checkpoint", "optimizer", "total"}
SCOPES = {"shared", "standalone", "cached", "amortized"}


@dataclass
class CostRecord:
    stage: str
    wall_seconds: float
    scope: str = "standalone"
    depth: int = 0
    cache_key: str | None = None
    reuse_count: int = 1
    estimated_flops: float | None = None
    estimate_basis: str | None = None
    failed: bool = False
    device: str | None = None


class CostLedger:
    def __init__(self, device="cpu", *, clock=None, synchronizer=None):
        self.device = str(device)
        self.records = []
        self.counts = dict.fromkeys(("optimizer_steps", "processed_samples", "forward_samples", "backward_samples", "per_example_gradients"), 0)
        self._clock = clock or time.perf_counter
        self._sync = synchronizer or synchronize
        self._depth = 0

    @contextmanager
    def measure(self, stage, *, scope="standalone", cache_key=None, reuse_count=1, estimated_flops=None, estimate_basis=None):
        if stage not in STAGES or scope not in SCOPES:
            raise ValueError("Unknown accounting stage or scope")
        if type(reuse_count) is not int or reuse_count < 1:
            raise ValueError("reuse_count must be a positive integer")
        if estimated_flops is not None and (estimated_flops < 0 or not estimate_basis):
            raise ValueError("FLOP estimates require a nonnegative value and basis")
        if scope == "cached" and not cache_key:
            raise ValueError("Cached records require a provenance key")
        self._sync(self.device)
        start, depth = self._clock(), self._depth
        self._depth += 1
        failed = False
        try:
            yield self
        except BaseException:
            failed = True
            raise
        finally:
            self._sync(self.device)
            self._depth -= 1
            self.records.append(CostRecord(stage, self._clock() - start, scope, depth, cache_key,
                                           reuse_count, estimated_flops, estimate_basis, failed, self.device))

    def add_counts(self, **counts):
        for name, value in counts.items():
            if name not in self.counts or type(value) is not int or value < 0:
                raise ValueError("Counters require known names and nonnegative integers")
        for name, value in counts.items():
            self.counts[name] += value

    @property
    def elapsed_seconds(self):
        """Top-level timed regions only; nested timings are diagnostic, not added twice."""
        return sum(r.wall_seconds for r in self.records if r.depth == 0)

    def to_dict(self):
        estimates = [r.estimated_flops for r in self.records if r.depth == 0]
        return {"device": self.device, "records": [asdict(r) for r in self.records], "counts": dict(self.counts),
                "measured_wall_seconds": self.elapsed_seconds,
                "estimated_flops": sum(estimates) if estimates and all(v is not None for v in estimates) else None,
                "amortized_wall_seconds": sum(r.wall_seconds / r.reuse_count for r in self.records if r.depth == 0),
                "timing_boundary": "host wall clock synchronized on selected device before/after each region; includes host work and completion wait, excludes pre-region drain; nested intervals are not summed; use total context for complete runtime"}

    def state_dict(self):
        return deepcopy(self.to_dict())

    def load_state_dict(self, state, *, allow_device_change=False):
        if self._depth:
            raise RuntimeError("Cannot restore an active ledger")
        if state["device"] != self.device and not allow_device_change:
            raise ValueError("Checkpoint device differs from ledger")
        self.records = [CostRecord(**dict(r, device=r.get("device") or state["device"])) for r in state["records"]]
        self.counts = dict(state["counts"])


def memory_snapshot(device="cpu"):
    """RSS is lifetime; CUDA allocator peaks are since last reset or process start.

    Reserved memory is allocator cache, not total driver usage. MPS has no peak.
    """
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"peak_process_rss_bytes": int(rss if platform.system() == "Darwin" else rss * 1024),
              "process_peak_scope": "process lifetime, including work before this experiment",
              "backend_current_allocated_bytes": None, "backend_driver_allocated_bytes": None,
              "backend_current_reserved_bytes": None, "peak_backend_reserved_bytes": None,
              "peak_backend_bytes": None, "backend_peak_note": "Unsupported; no backend peak measurement"}
    if str(device) == "mps":
        import torch
        synchronize(device)
        result["backend_current_allocated_bytes"] = torch.mps.current_allocated_memory()
        result["backend_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
    if str(device).split(":")[0] == "cuda":
        import torch
        synchronize(device)
        result.update(backend_current_allocated_bytes=torch.cuda.memory_allocated(device),
                      backend_current_reserved_bytes=torch.cuda.memory_reserved(device),
                      peak_backend_bytes=torch.cuda.max_memory_allocated(device),
                      peak_backend_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      backend_peak_note="PyTorch CUDA allocator peak since last reset_peak_memory_stats on this device, or process start; includes pre-existing allocations; reserved is cache, not total GPU usage")
    return result


def reset_memory_peaks(device="cpu"):
    """Explicit boundary; does not free memory or reset process RSS."""
    if str(device).split(":")[0] == "cuda":
        import torch
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
