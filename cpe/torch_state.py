"""Optional integration with the repository's trusted checkpoint and global RNG format."""
from copy import deepcopy


class TorchState:
    """State callbacks for compatible eager models at optimizer-step boundaries.

    Use in the same device configuration as the source checkpoint. Construct the
    matching optimizer and scheduler before restoring. This adapter supports
    persistent registered state, FP32 single-process training and global RNGs.
    Implement custom callbacks for AMP, accumulated gradients, private generators,
    custom module modes, or additional mutable state. Snapshots use device memory.
    """

    def __init__(self, model, optimizer, scheduler=None):
        from src.training import _restore_rng, _rng_state

        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self._capture_rng = _rng_state
        self._restore_rng = _restore_rng

    def snapshot(self):
        return deepcopy(dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                             scheduler=self.scheduler.state_dict() if self.scheduler is not None else None,
                             module_modes={n: m.training for n, m in self.model.named_modules()},
                             rng=self._capture_rng()))

    def restore(self, state):
        # Optimizers can retain references into the supplied state on matching devices.
        modules = dict(self.model.named_modules())
        modes = state.get("module_modes")
        if modes is None and isinstance(state.get("model_training"), bool):
            # The historical checkpoint records a single, uniform training mode.
            modes = dict.fromkeys(modules, state["model_training"])
        if modes is None or set(modes) != set(modules) or not all(type(v) is bool for v in modes.values()):
            raise ValueError("Provide a training mode for every matching module")
        if (state.get("scheduler") is None) != (self.scheduler is None):
            raise ValueError("Scheduler configuration differs from the checkpoint")
        if state.get("scaler") is not None:
            raise ValueError("AMP scaler checkpoints require a custom backend")
        if self._capture_rng().keys() != state["rng"].keys():
            raise ValueError("Checkpoint and destination RNG devices differ")
        self.model.load_state_dict(deepcopy(state["model"]), strict=True)
        self.optimizer.load_state_dict(deepcopy(state["optimizer"]))
        if self.scheduler is not None:
            self.scheduler.load_state_dict(deepcopy(state["scheduler"]))
        self.optimizer.zero_grad(set_to_none=True)
        for name, module in modules.items():
            module.training = modes[name]
        self._restore_rng(deepcopy(state["rng"]))
