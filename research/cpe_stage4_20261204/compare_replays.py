"""Compare D01 technical replays against the historical reference for each example."""
import csv
import json
import sys
from decimal import Decimal

from independent_analysis import ARCHIVE, BRANCHES, HERE, mean


def comparisons(left_path, right_path):
    left, right = [json.loads(path.read_text(), parse_float=Decimal) for path in (left_path, right_path)]
    if left["val_ids"] != right["val_ids"]:
        raise ValueError("Validation IDs or their order differ")
    lbranches, rbranches = left["branches"], right["branches"]
    ldiff, rdiff = [mean(branches["omit_A"]["ce"]) - mean(branches["omit_B"]["ce"])
                    for branches in (lbranches, rbranches)]
    for branch in BRANCHES:
        lbranch, rbranch = lbranches[branch], rbranches[branch]
        if lbranch["y"] != rbranch["y"] or len(lbranch["ce"]) != len(rbranch["ce"]):
            raise ValueError("Labels or sample counts differ")
        deltas = [abs(a - b) for a, b in zip(lbranch["ce"], rbranch["ce"])]
        delta = mean(rbranch["ce"]) - mean(lbranch["ce"])
        yield dict(reference=left_path.stem, replay=right_path.stem, branch=branch,
                   delta_mean_ce=delta, max_abs_sample_ce=max(deltas),
                   changed_ce=sum(d != 0 for d in deltas),
                   changed_predictions=sum(a != b for a, b in zip(lbranch["pred"], rbranch["pred"])),
                   reference_A_minus_B=ldiff, replay_A_minus_B=rdiff,
                   ordering_changed=((ldiff > 0) - (ldiff < 0)) != ((rdiff > 0) - (rdiff < 0)),
                   abs_mean_delta_over_reference_gap=abs(delta / ldiff) if ldiff else None)


def main():
    archive = ARCHIVE / "D01.json"
    runs = [HERE / "raw" / f"D01_{suffix}.json" for suffix in ("first", "repeat", "reverse")]
    pairs = [(archive, run) for run in runs] + [(runs[i], run) for i in range(2) for run in runs[i+1:]]
    writer = None
    for left, right in pairs:
        if left.exists() and right.exists():
            for row in comparisons(left, right):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
    if writer is None:
        sys.exit("No comparable raw replay records found.")


if __name__ == "__main__":
    main()
