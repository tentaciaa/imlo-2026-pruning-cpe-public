"""Verify and tabulate saved terminal results without running the model."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def write_csv(name, rows):
    if rows:
        with (HERE / name).open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def contrasts(full, a, b, selected):
    assert selected in ("A", "B") and all(math.isfinite(x) for x in (full, a, b))
    cost_a, cost_b = a - full, b - full
    random = (cost_a + cost_b) / 2
    oracle = min(cost_a, cost_b)
    chosen = {"A": cost_a, "B": cost_b}[selected]
    rule_gain, oracle_gain = random - chosen, random - oracle
    assert math.isclose(oracle_gain, abs(a - b) / 2, abs_tol=1e-15)
    assert math.isclose(abs(rule_gain), oracle_gain, abs_tol=1e-15)
    return dict(L_full=full, L_omit_A=a, L_omit_B=b, O_A=cost_a, O_B=cost_b,
                R=random, O_oracle=oracle, O_selected=chosen, G_rule=rule_gain,
                G_oracle=oracle_gain, absolute_choice_difference=abs(a - b))


def stats(values):
    return dict(mean=mean(values), median=median(values), minimum=min(values), maximum=max(values),
                positive=sum(x > 0 for x in values), negative=sum(x < 0 for x in values),
                tied=sum(x == 0 for x in values))


def check_quality(branch):
    """Reconstruct all four endpoints using every example, including absent classes."""
    from collections import Counter

    y, pred, ce = (branch[name] for name in ("y", "pred", "ce"))
    assert len(y) == len(pred) == len(ce) == 256
    assert all(0 <= x < 182 for x in (*y, *pred))
    assert all(math.isfinite(x) for x in ce)
    support, predicted = Counter(y), Counter(pred)
    hits = Counter(truth for truth, guess in zip(y, pred) if truth == guess)
    scores = dict(ce=mean(ce), top1=sum(hits.values()) / 256,
                  macro_recall=sum(hits[c] / support[c] for c in support) / 182,
                  macro_f1=sum(2 * hits[c] / (support[c] + predicted[c])
                               for c in support.keys() | predicted.keys()) / 182)
    for k, v in scores.items():
        assert math.isclose(branch["scores"][k], v, rel_tol=0, abs_tol=1e-11), k
    return scores


def branch_times(branch):
    action, cont1, cont2 = branch["updates"]
    row = dict(restore_seconds=branch["restore_seconds"], eval_seconds=branch["eval_seconds"])
    for key in ("data_seconds", "model_seconds", "total_seconds", "verification_seconds"):
        row["action_" + key] = action[key]
        row["continuation_" + key] = cont1[key] + cont2[key]
        row["three_updates_" + key] = action[key] + cont1[key] + cont2[key]
    return row


def collect():
    import hashlib

    path = HERE / "allocation.json"
    allocation = read(path)
    allocation_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    choices, quality, timing = [], [], []
    labels = None
    for d in allocation["decisions"]:
        path = HERE / "raw" / (d["decision_id"] + ".json")
        if not path.exists():
            continue
        raw = read(path)
        if raw["verified"] is not True:
            continue
        assert raw["physical_updates"] == 10 and raw["scientific_horizon"] == 4
        assert raw["val_ids"] == allocation["val_ids"]
        assert raw["source_sha256"] == d["checkpoint_sha256"] and raw["checkpoint"] == d["checkpoint"]
        assert raw["branch_order"] == d["branch_order"] and raw["candidates"] == d["candidates"]
        candidates = d["candidates"]
        selected = min(candidates, key=lambda k: (candidates[k]["loss"], candidates[k]["id"]))
        assert raw["allocation_sha256"] == allocation_hash
        assert raw["decision_id"] == d["decision_id"] and d["selected"] == raw["selected"] == selected
        assert (raw["seed"], raw["step"]) == (d["seed"], d["step"])
        assert all(c["observation_step"] <= d["step"] for c in candidates.values())
        item = {k: d[k] for k in ("decision_id", "seed", "step", "checkpoint", "selected")}
        for name, c in candidates.items():
            item.update({name + "_" + k: c[k] for k in ("id", "sequence_id", "loss", "observation_step")})
        branches = raw["branches"]
        full_times = branch_times(branches["full"])
        for name in ("full", "omit_A", "omit_B"):
            branch = branches[name]
            assert branch["restored"] == raw["branch_point_hashes"]
            labels = branch["y"] if labels is None else labels
            assert labels == branch["y"]
            assert [x["batch_size"] for x in branch["updates"]] == [128 if name == "full" else 127, 128, 128]
            quality.append(dict(decision_id=d["decision_id"], branch=name, **check_quality(branch)))
            times = branch_times(branch)
            timing.append(dict(decision_id=d["decision_id"], branch=name,
                               position=d["branch_order"].index(name) + 1,
                               full_position=d["branch_order"].index("full") + 1, **times,
                               **{k + "_minus_full": v - full_times[k] for k, v in times.items()}))
        costs = [branches[k]["scores"]["ce"] for k in ("full", "omit_A", "omit_B")]
        choices.append(dict(**item, **contrasts(*costs, selected)))
    return choices, quality, timing


if __name__ == "__main__":
    choices, quality, timing = collect()
    write_csv("kararlar.csv", choices)
    write_csv("kol_metrikleri.csv", quality)
    write_csv("kol_sureleri.csv", timing)
    if choices:
        for key in ("G_rule", "G_oracle", "absolute_choice_difference"):
            print(key, stats([row[key] for row in choices]))
