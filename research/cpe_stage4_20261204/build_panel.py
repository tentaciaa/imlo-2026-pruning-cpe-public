"""Build the preregistered independent targets using only training history."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "research/original_method/ayni_karar_20261203"
CONTROL = ARCHIVE.parent / "targeted_controls_20261203"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(scope, identity):
    return hashlib.sha256(f"cpe-stage4-v1|{scope}|{identity}".encode()).digest(), identity


def build():
    allocation = ARCHIVE / "allocation.json"
    old = json.loads(allocation.read_text())
    blocked = {c["sequence_id"] for d in old["decisions"] for c in d["candidates"].values()}
    old_ids = {c["id"] for d in old["decisions"] for c in d["candidates"].values()}
    pool = ROOT / "results/iwildcam_pilot/pool/pool.csv"
    with pool.open() as stream:
        rows = {r["sample_id"]: r for r in csv.DictReader(stream)}
    assert len(rows) == 10000 and all(r["split"] == "train" for r in rows.values())
    assert len(old_ids) == 36 and len(blocked) == 36
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in (allocation, pool)}
    branches = list(itertools.permutations(("full", "omit_A", "omit_B")))
    decisions = []
    for index, original in enumerate(old["decisions"][:6]):
        name = f"S4D{index+1:02}"
        seed, step = original["seed"], original["step"]
        trace = CONTROL / "controls" / f"seed{seed}" / "fixed/batches.jsonl"
        hashes[str(trace.relative_to(ROOT))] = sha(trace)
        latest = {}
        with trace.open() as stream:
            for n, line in enumerate(stream, 1):
                batch = json.loads(line)
                assert n == batch["step"]
                for sid, loss in zip(batch["ids"], batch["losses"], strict=True):
                    latest[sid] = (loss, n)
                if n == step:
                    break
        assert n == step
        eligible = [k for k in latest if rows[k]["sequence_id"] not in blocked and k not in old_ids]
        picks = {}
        for k in sorted(eligible, key=lambda k: rank(name+"/candidate", k)):
            seq = rows[k]["sequence_id"]
            if seq in blocked:
                continue
            blocked.add(seq)
            loss, observed = latest[k]
            picks["AB"[len(picks)]] = dict(id=k, pool_index=int(rows[k]["pool_index"]),
                                            sequence_id=seq, loss=loss, observation_step=observed)
            if len(picks) == 2:
                break
        ids = [p["id"] for p in picks.values()]
        bg = sorted(rows.keys()-set(ids), key=lambda k: rank(name+"/background", k))[:510]
        slots = (bg[:128], ids+bg[128:254], bg[254:382], bg[382:])
        assert all(len(b) == 128 for b in slots) and len(set(sum(slots, []))) == 512
        decisions.append(dict(decision_id=name, seed=seed, step=step, checkpoint=original["checkpoint"],
                              checkpoint_sha256=original["checkpoint_sha256"], candidates=picks,
                              A=picks["A"]["pool_index"], B=picks["B"]["pool_index"],
                              selected=min(picks, key=lambda s: (picks[s]["loss"],picks[s]["id"])),
                              n_observed=len(latest), n_available_before_pair=len(eligible),
                              batches=[[int(rows[k]["pool_index"]) for k in b] for b in slots],
                              branch_order=branches[index]))
    assert len({d["checkpoint"] for d in decisions}) == 6 and len(blocked) == 48
    assert len(set(old["val_ids"])) == len(old["val_ids"]) == 256
    assert all(k.startswith("iwildcam:2.0:val:") for k in old["val_ids"])
    return dict(decisions=decisions, pool_count=len(rows), source_hashes=hashes, val_ids=old["val_ids"])


if __name__ == "__main__":
    output = HERE / "panel_allocation.json"
    value = json.dumps(build(), indent=1) + "\n"
    if output.exists():
        if output.read_text() != value:
            raise ValueError("Frozen allocation has changed")
    else:
        output.write_text(value)
