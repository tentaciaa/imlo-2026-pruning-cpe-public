"""Audit saved records in the project NumPy environment."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from build_allocation import build

here = Path(__file__).resolve().parent
root = here.parents[2]
load = lambda name: json.loads((here / name).read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
allocation = load("allocation.json")
assert json.loads(json.dumps(build())) == allocation
receipt = load("cost_receipt.json")
for path, digest in receipt["source_hashes"].items():
    assert sha(root / path) == digest
pool = {int(r["pool_index"]): r["sample_id"] for r in csv.DictReader(
    (root / "results/iwildcam_pilot/pool/pool.csv").open())}
events = [json.loads(line) for line in (here / "cost.jsonl").read_text().splitlines()]
counts = Counter(e["event"] for e in events)
assert counts["decision_start"] == 18 and counts["branch_finished"] == 54
gains, opportunities, timings = [], [], []
physical = presentations = 0
labels = None
csv_results = list(csv.DictReader((here / "kararlar.csv").open()))
for d, tab in zip(allocation["decisions"], csv_results, strict=True):
    key = d["decision_id"]
    raw_file = here / "raw" / (key + ".json")
    raw = json.loads(raw_file.read_text())
    assert raw["verified"] and sha(raw_file) == receipt["raw_hashes"][key]
    assert raw["source_sha256"] == d["checkpoint_sha256"] == sha(root / d["checkpoint"])
    assert raw["allocation_sha256"] == sha(here / "allocation.json")
    assert raw["registration_sha256"] == sha(here / "ONKAYIT.md")
    assert raw["val_ids"] == allocation["val_ids"]
    for field in ("candidates", "selected", "decision_id", "seed", "step", "branch_order"):
        assert raw[field] == d[field]
    payload = here / "raw" / (key + "_bn.npz")
    assert raw["bn_npz_sha256"] == sha(payload)
    values = {}
    reservations = [(e["branch"],e["index"]) for e in events
                    if e.get("decision_id") == key and e["event"] == "update_reservation"]
    assert reservations == [("context",0)] + [(name,i) for name in d["branch_order"] for i in (1,2,3)]
    context = raw["context_update"]
    assert context["ids"] == [pool[i] for i in d["batches"][0]]
    assert context["slots"] == list(range(128)) and context["denominator"] == 128
    presentations += len(context["ids"])
    physical += 1
    with np.load(payload) as bn:
        for name, branch in raw["branches"].items():
            assert branch["restored"] == raw["branch_point_hashes"]
            for i,u in enumerate(branch["updates"],1):
                slots = [j for j in range(128) if i != 1 or (name,j) not in (("omit_A",0),("omit_B",1))]
                assert u["slots"] == slots and u["denominator"] == u["batch_size"] == len(slots)
                assert u["learning_rates"] == [0.1]
                assert u["ids"] == [pool[d["batches"][i][j]] for j in slots]
                full = raw["branches"]["full"]["updates"][i-1]
                assert u["augment_sha256"] == [full["augment_sha256"][j] for j in slots]
                physical += 1
                presentations += len(slots)
            for stage,increment in [("action",1),("terminal",3)]:
                diffs = {}
                for field in [k.split("/",1)[1] for k in bn.files if k.startswith("context/")]:
                    value = bn[f"{name}/{stage}/{field}"]
                    kind = field.rsplit(".",1)[1]
                    if kind == "num_batches_tracked":
                        assert value == bn["context/"+field] + increment
                    else:
                        diff = float(np.abs(value-bn[f"full/{stage}/{field}"]).max())
                        diffs[kind] = max(diffs.get(kind,0),diff)
                assert diffs == branch["bn_difference_from_full"][stage]
            y, p, ce = (np.array(branch[k]) for k in ("y","pred","ce"))
            assert y.shape == p.shape == ce.shape == (256,)
            if labels is None:
                labels = y
            assert np.array_equal(labels,y)
            cm = np.bincount(y*182+p,minlength=182**2).reshape(182,182)
            hit = cm.diagonal()
            recall = hit / np.maximum(1,cm.sum(1))
            f1 = 2*hit / np.maximum(1,cm.sum(1)+cm.sum(0))
            endpoints = dict(top1=hit.sum()/256, macro_recall=recall.mean(), macro_f1=f1.mean(), ce=ce.mean())
            assert all(abs(branch["scores"][k]-v)<1e-12 for k,v in endpoints.items())
            values[name] = endpoints["ce"]
            if name != "full":
                timings.append(branch["updates"][0]["total_seconds"] -
                               raw["branches"]["full"]["updates"][0]["total_seconds"])
    a,b = values["omit_A"],values["omit_B"]
    gain = (b-a)/2 if d["selected"]=="A" else (a-b)/2
    oracle = abs(b-a)/2
    assert tab["decision_id"] == key and abs(float(tab["G_rule"])-gain)<1e-12
    assert abs(float(tab["G_oracle"])-oracle)<1e-12
    gains.append(gain)
    opportunities.append(oracle)
    print(key, f"{gain:+.9f}", f"{oracle:.9f}")
assert physical == receipt["complete_updates"] == counts["update_reservation"] == 180
assert len(gains)==18 and presentations==23004
for label,seq in [("rule",gains),("oracle",opportunities),("omit-minus-full action time (s)",timings)]:
    print(label, mean(seq),median(seq),min(seq),max(seq),sum(x>0 for x in seq),sum(x<0 for x in seq))
print("Physical updates, training presentations, completed branch evaluations",physical,presentations,counts["branch_finished"])
