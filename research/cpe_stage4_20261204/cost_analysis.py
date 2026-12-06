"""Read decision times from raw records and the supervisor log."""
import csv
import json
import sys

from independent_analysis import HERE


def cost_row(path, completed):
    raw = json.loads(path.read_text())
    result = raw["result"]
    costs = result["costs"]
    branches = result["branches"].values()
    branch_raw = raw["branches"].values()
    measurements = {k: costs[k] for k in ("selection_seconds", "source_restore_seconds",
                                           "context_seconds", "snapshot_seconds", "metric_seconds")}
    for field in ("restore_seconds", "execution_seconds", "validation_seconds"):
        measurements["branch_" + field] = sum(b[field] for b in branches)
    residual = costs["total_seconds"] - sum(measurements.values())
    updates = [raw["context_update"]] + [u for b in branch_raw for u in b["updates"]]
    counts = dict(optimizer_updates=len(updates), processed_samples=sum(len(u["ids"]) for u in updates),
                  validation_samples=sum(len(b["ce"]) for b in branch_raw))
    if any(counts[k] != costs[k] for k in counts) or residual < -1e-6:
        raise ValueError(f"{path}: count or timing mismatch")
    return dict(run=raw["run_id"], scientific_horizon=result["scientific_horizon"], **counts,
                **measurements, workflow_residual_seconds=residual, workflow_seconds=costs["total_seconds"],
                decision_pre_write_seconds=raw["decision_seconds"],
                decision_including_write_seconds=completed[raw["run_id"]], **raw["memory"])


def main():
    events = [json.loads(line) for line in (HERE/"ledger.jsonl").read_text().splitlines()]
    completed = {e["run_id"]: e["decision_including_write_seconds"] for e in events
                 if e["event"] == "decision_complete"}
    rows = [cost_row(path, completed) for path in sorted((HERE / "raw").glob("*.json"))]
    if not rows:
        sys.exit("No completed decisions found.")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
