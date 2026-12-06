"""Read the frozen same-decision archive without opening data or checkpoint paths."""

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

from .metrics import decision_metrics
from .workflow import Candidate, last_observed_loss

BRANCHES = ("full", "omit_A", "omit_B")
CE_CHECK_ATOL = 1e-12
PUBLISHED_FIELDS = (
    "L_full", "L_omit_A", "L_omit_B", "O_A", "O_B", "R", "O_oracle",
    "O_selected", "G_rule", "G_oracle", "absolute_choice_difference",
)


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _number(value, field):
    _require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
             f"Invalid {field}: expected a finite nonnegative number")
    return value


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _prepare(decision, seen_ids, seen_sequences, pool_count):
    candidates = decision["candidates"]
    _require(set(candidates) == {"A", "B"}, "Expected two candidates")
    batches = decision["batches"]
    _require(len(batches) == 4 and all(len(b) == 128 for b in batches),
             "Expected four frozen batches of size 128")
    indices = [i for batch in batches for i in batch]
    _require(len(set(indices)) == len(indices) and
             all(type(i) is int and 0 <= i < pool_count for i in indices),
             "Invalid or duplicate allocated pool indices")
    _require(2 <= decision["n_available_before_pair"] <= decision["n_observed"] <= pool_count,
             "Invalid eligible and observed counts")
    for slot, name in enumerate("AB"):
        c = candidates[name]
        _require(c["id"].startswith("iwildcam:2.0:train:") and c["id"] not in seen_ids
                 and c["sequence_id"] not in seen_sequences, "Repeated or invalid candidate")
        seen_ids.add(c["id"])
        seen_sequences.add(c["sequence_id"])
        _require(0 < c["observation_step"] <= decision["step"], "Ineligible observation step")
        _require(decision[name] == c["pool_index"] == batches[1][slot], "Candidate slot mismatch")
        _number(c["loss"], "cached loss")
    pair = tuple(Candidate(candidates[k]["id"], candidates[k]["loss"]) for k in "AB")
    selected_id = last_observed_loss(pair)
    _require(decision["selected"] in candidates and candidates[decision["selected"]]["id"] == selected_id,
             "Frozen predecision selection mismatch")
    _require(sorted(decision["branch_order"]) == sorted(BRANCHES), "Invalid branch order")


def _check_update(update, slots, pool_indices, pool_to_id, id_to_pool):
    _require(update["slots"] == slots and update["batch_size"] == update["denominator"] == len(slots),
             "Invalid slots, batch size or loss denominator")
    ids = update["ids"]
    hashes = update["augment_sha256"]
    _require(len(ids) == len(hashes) == len(slots), "Incomplete training inputs")
    for slot, identity, digest in zip(slots, ids, hashes):
        i = pool_indices[slot]
        _require(identity.startswith("iwildcam:2.0:train:") and re.fullmatch("[0-9a-f]{64}", digest)
                 and pool_to_id.setdefault(i, identity) == identity
                 and id_to_pool.setdefault(identity, i) == i, "Inconsistent training ID or augmentation")
    _require(bool(update["learning_rates"]), "Missing learning rates")
    for rate in update["learning_rates"]:
        _number(rate, "learning rate")
    for key in ("total_seconds", "data_seconds", "model_seconds", "verification_seconds"):
        _number(update[key], key)
    return len(slots)


def _reconstruct(d, raw, val_ids, allocation_hash, registration_hash, pool_to_id, id_to_pool, labels):
    for field in ("decision_id", "seed", "step", "checkpoint", "selected", "candidates", "branch_order"):
        _require(raw[field] == d[field], f"Allocation mismatch for {field}")
    _require(raw["verified"] is True and raw["allocation_sha256"] == allocation_hash
             and raw["registration_sha256"] == registration_hash
             and raw["source_sha256"] == d["checkpoint_sha256"], "Invalid provenance")
    _require(raw["val_ids"] == val_ids, "Validation ID/order mismatch")
    branches = raw["branches"]
    _require(set(branches) == set(BRANCHES), "Missing or unexpected branch")
    point = raw["branch_point_hashes"]
    for hashes in (point, raw["source_restored"]):
        _require(set(hashes) == {"model", "optimizer", "rng"} and
                 all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()), "Invalid state digests")
    slots = list(range(128))
    train_count = _check_update(raw["context_update"], slots, d["batches"][0], pool_to_id, id_to_pool)
    full_updates = branches["full"]["updates"]
    _require(len(full_updates) == 3, "Expected three full updates")
    for k, c in d["candidates"].items():
        _require(full_updates[0]["ids"]["AB".index(k)] == c["id"], "Action candidate identity mismatch")
    endpoints, published, update_seconds = [], [], []
    for name in BRANCHES:
        b = branches[name]
        _require(b["restored"] == point and len(b["updates"]) == 3, "Invalid branch start or horizon")
        for i, u in enumerate(b["updates"]):
            kept = [s for s in slots if i or (name, s) not in (("omit_A", 0), ("omit_B", 1))]
            train_count += _check_update(u, kept, d["batches"][i+1], pool_to_id, id_to_pool)
            for key in ("ids", "augment_sha256"):
                _require(u[key] == [full_updates[i][key][s] for s in kept], f"Unmatched {key}")
            _require(u["learning_rates"] == full_updates[i]["learning_rates"], "Unmatched learning rates")
            update_seconds.append(u["total_seconds"])
        _require(b["y"] == labels and len(labels) == len(val_ids) and len(b["pred"]) == len(val_ids)
                 and all(type(v) is int and 0 <= v < 182 for v in (*labels, *b["pred"])),
                 "Inconsistent validation labels or predictions")
        _require(len(b["ce"]) == len(val_ids), "Incomplete per-image validation losses")
        loss = mean(_number(x, "per-image CE") for x in b["ce"])
        reported = _number(b["scores"]["ce"], "reported CE")
        _require(abs(loss - reported) <= CE_CHECK_ATOL, "Per-image CE differs from reported mean")
        endpoints.append(loss)
        published.append(reported)
    updates = 1 + sum(len(b["updates"]) for b in branches.values())
    _require(raw["physical_updates"] == updates and raw["scientific_horizon"] == 4, "Update count mismatch")
    costs = dict(decision_id=d["decision_id"], optimizer_updates=updates, training_samples=train_count,
                 validation_samples=len(val_ids)*len(branches), scientific_horizon=4,
                 source_restoration_seconds=_number(raw["source_restore_seconds"], "source restoration"),
                 snapshot_seconds=_number(raw["branch_snapshot_seconds"], "snapshot"),
                 branch_restoration_seconds=sum(_number(b["restore_seconds"], "restore") for b in branches.values()),
                 context_update_seconds=raw["context_update"]["total_seconds"],
                 branch_updates_seconds=math.fsum(update_seconds),
                 validation_including_metrics_seconds=sum(_number(b["eval_seconds"], "validation") for b in branches.values()),
                 decision_seconds=_number(raw["decision_seconds"], "decision time"))
    row = {key: d[key] for key in ("decision_id", "seed", "step", "checkpoint", "selected")}
    for name in "AB":
        row.update({f"{name}_{key}": value for key, value in d["candidates"][name].items()})
    row.update(decision_metrics(d["selected"], *endpoints))
    row["stage"] = d["step"] // 59
    original = decision_metrics(d["selected"], *published)
    row["published_max_abs_error"] = max(abs(row[k] - original[k]) for k in PUBLISHED_FIELDS)
    return row, costs


def load_archive(path):
    """Return decision rows and historical cost accounting for the frozen archive."""
    base = Path(path)
    record = "archive metadata"
    try:
        allocation_data = (base / "allocation.json").read_bytes()
        allocation_sha = _digest(allocation_data)
        allocation = json.loads(allocation_data)
        receipt = json.loads((base / "cost_receipt.json").read_bytes())
        register = {name: sha for sha, name in (line.split() for line in
                    (base / "preregistration.sha256").read_text().splitlines())}
        registration = register["ONKAYIT.md"]
        _require(re.fullmatch("[0-9a-f]{64}", registration) and register["allocation.json"] == allocation_sha,
                 "Allocation differs from preregistration")
        for name, digest in (("ONKAYIT.md", registration), ("allocation.json", allocation_sha)):
            _require([v for k, v in receipt["source_hashes"].items() if Path(k).name == name and
                      Path(k).parent.name == "ayni_karar_20261203"] == [digest], "Receipt/register mismatch")
        decisions = allocation["decisions"]
        ids = [d["decision_id"] for d in decisions]
        _require(len(ids) == len(set(ids)) == receipt["cumulative_complete_decisions"] and
                 set(ids) == set(receipt["raw_hashes"]) and all(re.fullmatch("D[0-9]+", i) for i in ids)
                 and ids, "Incomplete or invalid decision roster")
        val_ids = allocation["val_ids"]
        _require(len(val_ids) == len(set(val_ids)) == 256 and all(v.startswith("iwildcam:2.0:val:") for v in val_ids),
                 "Invalid frozen validation IDs")
        seen_ids, seen_sequences = set(), set()
        for d in decisions:
            record = d["decision_id"]
            _prepare(d, seen_ids, seen_sequences, allocation["pool_count"])
        rows, ledger = [], []
        pool_to_id, id_to_pool = {}, {}
        labels = None
        for d in decisions:
            record = d["decision_id"]
            payload = (base / "raw" / (record + ".json")).read_bytes()
            _require(_digest(payload) == receipt["raw_hashes"][record], "Raw SHA-256 differs from cost receipt")
            raw = json.loads(payload)
            if labels is None:
                labels = raw["branches"]["full"]["y"]
            row, cost = _reconstruct(d, raw, val_ids, allocation_sha, registration, pool_to_id, id_to_pool, labels)
            rows.append(row)
            ledger.append(cost)
        record = "cost receipt"
        updates = sum(c["optimizer_updates"] for c in ledger)
        _require(updates == receipt["complete_updates"] == receipt["reserved_updates"]
                 and receipt["incomplete_update_reservations"] == [], "Incomplete physical update ledger")
        costs = dict(per_decision=ledger, optimizer_updates=updates,
                     training_samples=sum(c["training_samples"] for c in ledger),
                     validation_samples=sum(c["validation_samples"] for c in ledger),
                     total_diagnostic_elapsed_seconds=_number(receipt["total_diagnostic_elapsed_seconds"], "elapsed time"),
                     measured_phases_seconds={k: _number(v, k) for k, v in receipt["phases_seconds"].items()},
                     historical_selection_seconds=None, historical_cpe_metric_seconds=None)
        return rows, costs
    except (KeyError, OSError, TypeError, ValueError, IndexError, AttributeError) as exc:
        raise ValueError(f"{record}: {exc}") from exc
