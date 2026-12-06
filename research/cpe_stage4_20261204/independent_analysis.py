"""Audit the raw per-example cross-entropies using decimal arithmetic."""
import argparse
import csv
import json
import sys
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 64
HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "original_method/ayni_karar_20261203/raw"
BRANCHES = ["full", "omit_A", "omit_B"]


def mean(values):
    return sum(values) / len(values) if values else None


def raw_row(path):
    raw = json.loads(path.read_text(), parse_float=Decimal)
    result = raw.get("result", raw)
    chosen = result["selected"]
    samples = [raw["branches"][key]["ce"] for key in BRANCHES]
    ids = raw["val_ids"]
    if not ids or len(set(ids)) != len(ids) or any(len(s) != len(ids) for s in samples):
        raise ValueError(f"{path}: invalid validation IDs or counts")
    if any(not Decimal(v).is_finite() or v < 0 for branch in samples for v in branch):
        raise ValueError(f"{path}: invalid cross-entropy")
    if chosen not in ("A", "B"):
        raise ValueError(f"{path}: invalid choice")
    full, a, b = map(mean, samples)
    oa, ob = a - full, b - full
    selected = {"A": oa, "B": ob}[chosen]
    random = (oa + ob) / 2
    g = random - min(oa, ob)
    gain = random - selected
    regret = selected - min(oa, ob)
    row = dict(run=path.stem, selected=chosen, L_full=full, L_omit_A=a,
               L_omit_B=b, O_A=oa, O_B=ob, R=random, O_selected=selected,
               O_oracle=min(oa, ob), G_rule=gain, G_oracle=g, regret=regret,
               correct=int(regret == 0) if g else None, fraction=gain / g if g else None)
    if "result" in raw:
        differences = [abs(row[k] - result[k]) for k in row
                       if k in result and isinstance(row[k], (int, Decimal)) and result[k] is not None]
        row["max_CPE_delta"] = max(differences)
        if row["max_CPE_delta"] > Decimal("1e-12"):
            raise ValueError(f"{path}: CPE numerical tolerance exceeded")
        for key in ("correct", "fraction"):
            if row[key] != result[key]:
                raise ValueError(f"{path}: {key} mismatch")
    return row


def aggregate(rows):
    gains = [r["G_rule"] for r in rows]
    opportunities = [r["G_oracle"] for r in rows]
    scored = [r for r in rows if r["correct"] is not None]
    return dict(n=len(rows), scored=len(scored), correct=sum(r["correct"] for r in scored),
                accuracy=mean([Decimal(r["correct"]) for r in scored]), mean_G=mean(gains),
                mean_g=mean(opportunities), sum_G=sum(gains), sum_g=sum(opportunities),
                mean_regret=mean([r["regret"] for r in rows]),
                mean_ratio=mean([r["fraction"] for r in scored]),
                ratio_of_sums=sum(gains) / sum(opportunities) if sum(opportunities) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("archive", "technical", "panel"))
    parser.add_argument("table", choices=("decisions", "summary", "loo"))
    args = parser.parse_args()
    folder = ARCHIVE if args.group == "archive" else HERE / "raw"
    paths = sorted(folder.glob("*.json"))
    if args.group != "archive":
        paths = [p for p in paths if p.stem.startswith("D01_") == (args.group == "technical")]
    if args.group == "panel":
        targets = {r["decision_id"] for r in json.loads((HERE / "panel_allocation.json").read_text())["decisions"]}
        present = {p.stem for p in paths}
        if not present <= targets or (args.table != "decisions" and present != targets):
            parser.exit(2, "The panel summary requires all six frozen decisions.\n")
    rows = [raw_row(p) for p in paths]
    if not rows:
        parser.exit(2, "No complete raw decision records found.\n")
    if args.table == "summary":
        rows = [aggregate(rows)]
    elif args.table == "loo":
        rows = [dict(excluded=r["run"], **aggregate(rows[:i] + rows[i+1:])) for i, r in enumerate(rows)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
