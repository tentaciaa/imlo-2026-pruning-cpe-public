"""Recalculate terminal study metrics and CPE speed from recorded measurements."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "results/iwildcam_main"
LIVE = ROOT / "research/cpe_stage5_2_20261205/live"


def load(path):
    return json.loads(path.read_text())


def verify():
    paired = list(csv.DictReader((MAIN / "analysis/paired.csv").read_text().splitlines()))
    runs = load(MAIN / "campaign_status.json")["runs"]
    assert len(runs) == 14 and len(paired) == 28
    times, metrics = {}, {}
    samples = steps = 0
    for run in runs:
        seed, arm = run["seed"], run["arm"]
        folder = MAIN / f"seed{seed}" / arm
        result = load(folder / "result.json")
        assert result["status"] == run["status"] == "completed" and result["epoch"] == 10
        samples += result["samples"]
        steps += result["steps"]
        times[seed, arm] = run["attempt_seconds"]
        for split in ("id_val", "val"):
            evaluation = load(folder / "evaluations" / f"epoch_10_{split}.json")
            cm = evaluation["confusion_matrix"]
            assert len(cm) == 182 and all(len(row) == 182 for row in cm)
            n = sum(map(sum, cm))
            assert n == evaluation["sample_count"]
            diag = [row[i] for i, row in enumerate(cm)]
            supports = [sum(row) for row in cm]
            preds = list(map(sum, zip(*cm)))
            top = sum(diag) / n
            f1 = mean(2*d/(s+p) if s+p else 0 for d,s,p in zip(diag,supports,preds))
            recall = mean(d/s if s else 0 for d,s in zip(diag,supports))
            scores = (top, f1, recall)
            for key, score in zip(("top1_accuracy", "macro_f1", "macro_recall"), scores):
                assert isclose(score, evaluation[key], abs_tol=1e-12)
            metrics[seed, arm, split] = scores

    gains, savings = [], []
    for row in paired:
        seed, arm, split = int(row["seed"]), row["arm"], row["split"]
        scores, full = metrics[seed, arm, split], metrics[seed, "full", split]
        delta = [100*(s-f) for s,f in zip(scores,full)]
        saved = 100*(1-times[seed,arm]/times[seed,"full"])
        for key,value in zip(("top1_delta_pp","macro_f1_delta_pp","macro_recall_delta_pp","time_saving_pct"), (*delta,saved)):
            assert isclose(value, float(row[key]), abs_tol=1e-10)
        if split == "val":
            passed = delta[0]>=-1 and delta[1]>=-.1 and delta[2]>=-.1 and saved>=10
            assert passed == (row["practical_success"] == "True")
            if arm == "random25":
                gains.append(delta[0])
                savings.append(saved)
    assert len(gains) == 2
    print(f"14 fits; {samples:,} presentations, {steps:,} optimizer updates.")
    print(f"Random25 vs Full: OOD Top-1 {mean(gains):+.4f} pp; time saved {mean(savings):.4f}%.")
    pairs = load(LIVE / "pairs.json")
    assert len({p["decision"] for p in pairs}) == len(pairs) == 24
    readings = [p["times"] for p in pairs]
    print(f"CPE median paired time reduction: {median(100*(1-p['R']/p['F']) for p in readings):.4f}%.")
    print("All 28 terminal paired comparison rows reproduced from saved validation confusion matrices and supervisor times.")


if __name__ == "__main__":
    verify()
