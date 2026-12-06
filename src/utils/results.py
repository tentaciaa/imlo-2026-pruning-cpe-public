"""Atomic JSON artifacts and non-overwriting experiment directories."""
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import tempfile
from uuid import uuid4
from .config import content_hash, file_hash, validate_config


def write_json(path, value, *, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class ExperimentStore:
    STATUSES = {"proposed", "running", "completed", "failed", "interrupted"}
    TRANSITIONS = {"proposed": {"running", "failed"}, "running": {"completed", "failed", "interrupted"},
                   "interrupted": {"running", "failed"}, "failed": set(), "completed": set()}

    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def create(cls, root, config, *, manifest_path=None, seed=None):
        validate_config(config)
        digest = content_hash(config)
        run_id = f"{config['experiment_id']}-{digest[:12]}-{uuid4().hex[:12]}"
        store = cls(Path(root) / run_id)
        store.path.mkdir(parents=True, exist_ok=False)
        write_json(store.path / "config.json", config)
        write_json(store.path / "identity.json", {"run_id": run_id, "config_hash": digest,
                   "manifest_hash": file_hash(manifest_path) if manifest_path else None, "seed": seed})
        write_json(store.path / "status.json", {"status": "proposed", "updated_at": datetime.now(timezone.utc).isoformat()})
        return store

    def set_status(self, status, *, detail=None):
        if status not in self.STATUSES:
            raise ValueError("Unknown experiment status")
        previous = json.loads((self.path / "status.json").read_text())["status"]
        if status not in self.TRANSITIONS[previous]:
            raise ValueError(f"Invalid status transition {previous} -> {status}")
        write_json(self.path / "status.json", {"status": status, "detail": detail,
                   "updated_at": datetime.now(timezone.utc).isoformat()}, overwrite=True)

    def save(self, name, value):
        if Path(name).name != name or not name.endswith(".json") or name in {"identity.json", "config.json", "status.json"}:
            raise ValueError("Use a plain, nonreserved JSON artifact filename")
        write_json(self.path / name, value)
