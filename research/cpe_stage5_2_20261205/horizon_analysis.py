"""Compare completed, gated R arms to their own precommitted h=2 reference."""
import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
LIVE = HERE / "live"
MARK = "\n## Continuation horizon\n"


def read(path):
    return json.loads(path.read_text())


def outcome(record):
    loss = {k: mean(record["branches"]["omit_" + k]["ce"]) for k in "AB"}
    diff = loss["B"]-loss["A"]
    signed = diff if record["selected"]=="A" else -diff
    return dict(ce_A=loss["A"],ce_B=loss["B"],gap=signed,
                preferred="A" if diff>0 else "B" if diff<0 else "tie",
                G=signed/2,g=abs(diff)/2,regret=(abs(diff)-signed)/2)


def main():
    manifest=read(HERE/"manifest.json")
    path=LIVE/"horizons.json"
    arms=read(path) if path.exists() else []
    pairs={p["decision"]:p for p in read(LIVE/"pairs.json")} if (LIVE/"pairs.json").exists() else {}
    rows=[]
    for key in manifest["horizon_decisions"]:
        applicable=[a for a in arms if a["decision"]==key and a["passed"]]
        if not applicable:
            continue
        primary=pairs[key]
        assert primary["passed"]
        path=primary["raw"]["R"]
        records=[(2,primary["times"]["R"],path)]
        records.extend((a["h"],a["seconds"],a["raw"]) for a in applicable if a["primary_raw"]==path)
        reference=outcome(read(LIVE/path))
        for h,seconds,raw in sorted(records):
            rec=read(LIVE/raw)
            assert rec["h"]==h and rec["decision"]==key
            out=outcome(rec)
            calls=rec["calls"]
            rows.append(dict(decision=key,h=h,scientific_horizon=h+2,raw=raw,seconds=seconds,
                             updates=sum(k=="update" for k,b,n in calls),
                             processed=sum(n for k,b,n in calls if k=="update"),
                             validation=sum(n for k,b,n in calls if k=="validate"),
                             selected=rec["selected"],**out,gap256_h2=reference["gap"],
                             preference_changed=int(out["preferred"]!=reference["preferred"]),
                             gap_change=out["gap"]-reference["gap"],G_change=out["G"]-reference["G"],
                             regret_change=out["regret"]-reference["regret"]))
    lines=[MARK,"I use h for the number of training updates after the omission. Counting the shared context update and "
                "the omission update gives a training horizon of h+2 updates per path. I compared each decision "
                "with its own two-branch result at h=2.",""]
    if rows:
        with (HERE/"horizon_comparison.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        lines.extend(["| h | Decisions | Preferences differing from h=2 | Mean absolute change in CE gap | Mean G | Mean regret | Updates / training presentations / validation evaluations | Mean time (s) |",
                      "|---:|---:|---:|---:|---:|---:|---|---:|"])
        for h in (0,1,2):
            selected=[r for r in rows if r["h"]==h]
            if selected:
                r=selected[0]
                lines.append(f"| {h} | {len(selected)} | {sum(r['preference_changed'] for r in selected)} | "
                             f"{mean(abs(r['gap_change']) for r in selected):.6f} | {mean(r['G'] for r in selected):.6f} | "
                             f"{mean(r['regret'] for r in selected):.6f} | {r['updates']} / {r['processed']} / {r['validation']} | "
                             f"{mean(r['seconds'] for r in selected):.2f} |")
        lines.extend(["","I included only arms that passed the checks recorded during the live run. Those checks matched "
            "the starting checkpoint, training context, candidates, choice, shared update inputs, and validation IDs "
            "and labels. I report both CE values, the change in preference, the signed gap, gain and regret for "
            "each decision in `horizon_comparison.csv`."])
    else:
        lines.append("I found no verified h=0 or h=1 endpoints from which to measure changes in preference or cost.")
    doc=HERE/"SENSITIVITY_AND_REUSE.md"
    doc.write_text(doc.read_text().split(MARK)[0].rstrip()+"\n"+"\n".join(lines)+"\n")


if __name__=="__main__":
    main()
