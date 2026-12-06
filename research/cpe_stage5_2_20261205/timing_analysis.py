"""Recompute timing tables from the completed worker receipts without device calls."""
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "live"


def read(name):
    return json.loads((LIVE / name).read_text())


def save(name, rows):
    with (ROOT / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


ledger = [json.loads(line) for line in (LIVE / "ledger.jsonl").read_text().splitlines()]
setup = next(e["elapsed"] for e in ledger if e["event"] == "setup_complete")
ends = {e["key"]: e["inclusive_seconds"] for e in ledger if e["event"] == "end_arm"}
pairs, arms = [], []
for path in sorted((LIVE / "raw").glob("*.json")):
    raw = json.loads(path.read_text())
    key = raw["key"]
    costs = raw["result"]["costs"]
    row = dict(key=key, decision=raw["decision"], seed=raw["seed"], step=raw["step"],
               plan=key.split("_")[2], h=raw["h"], inclusive=ends[key],
               workflow=costs["total_seconds"])
    phases = {k: costs[k] for k in ("selection_seconds", "source_restore_seconds",
              "context_seconds", "snapshot_seconds", "metric_seconds")}
    branches = raw["result"]["branches"].values()
    for k in ("restore_seconds", "execution_seconds", "validation_seconds"):
        phases[k] = sum(b[k] for b in branches)
    row.update(phases, workflow_residual=row["workflow"] - sum(phases.values()),
               wrapper_residual=row["inclusive"] - row["workflow"])
    updates = [raw["context"]] + [u for b in raw["branches"].values() for u in b["updates"]]
    for k in ("data_seconds", "verification_seconds", "model_seconds"):
        row["nested_update_" + k] = sum(u[k] for u in updates)
    row["nested_eval_seconds"] = sum(b["eval_seconds"] for b in raw["branches"].values())
    row.update({k: costs[k] for k in ("optimizer_updates","processed_samples","validation_samples")})
    row.update(raw["memory"])
    arms.append(row)

for p in read("pairs.json"):
    f, r = (p["times"][k] for k in ("F","R"))
    raw = read(p["raw"]["F"])
    for plan in ("F", "R"):
        assert p["times"][plan] == ends[Path(p["raw"][plan]).stem]
    pairs.append(dict(pair=p["pair"],decision=p["decision"],seed=raw["seed"],step=raw["step"],
                      order=p["order"],F=f,R=r,difference=f-r,absolute_difference=abs(f-r),
                      percent=100*(f-r)/f))
assert len(arms)==60 and len(pairs)==24
save("timing_pairs.csv", pairs)
save("timing_arms.csv", arms)
groups = {"all":pairs,"FR":[p for p in pairs if p["order"]=="FR"],
          "RF":[p for p in pairs if p["order"]=="RF"],"exclude_first":pairs[1:]}
for p in pairs:
    groups.setdefault(f"{p['seed']}/{p['step']}", []).append(p)
summary=[]
for name, group in groups.items():
    for metric in ("F","R","difference","percent"):
        values=[p[metric] for p in group]
        summary.append(dict(group=name,metric=metric,n=len(group),mean=mean(values),
            median=median(values),sample_sd=stdev(values),minimum=min(values),maximum=max(values),
            aggregate_percent=100*sum(p["difference"] for p in group)/sum(p["F"] for p in group),
            negative_pairs=sum(p["difference"]<0 for p in group)))
save("timing_summary.csv",summary)
scales=[]
for n in (1,6,12,24,50,100,500,1000):
    for plan in ("F","R"):
        values=[p[plan] for p in pairs]
        estimate=setup+n*mean(values)
        observed=setup+sum(values[:n]) if n<=24 else None
        total=observed if observed is not None else estimate
        scales.append(dict(n=n,plan=plan,kind="prefix" if observed else "projection",
            setup=setup,incremental=total-setup,total=total,decisions_per_minute=60*n/total,
            mean_model=estimate,observed_minus_model=observed-estimate if observed else None,
            min_arm_scenario=setup+n*min(values),max_arm_scenario=setup+n*max(values)))
save("timing_scaling.csv",scales)
fig,ax=plt.subplots(figsize=(9,4))
for plan,color,label in [("F","#2a5599","Three branches"),("R","#b1511b","Two branches")]:
    ax.plot([p["pair"] for p in pairs],[p[plan] for p in pairs],"o-",color=color,label=label)
ax.set(xlabel="Preregistered pair order",ylabel="Elapsed time per arm (s)",xticks=[1,4,8,12,16,20,24])
ax.legend(); ax.grid(axis="y",alpha=.2); fig.tight_layout(); fig.savefig(ROOT/"timing_pairs.png",dpi=180)

lines=["# Stage 5.2 timing and scaling on the local device",""]
def paragraph(s):
    lines.extend([s,""])
def table(headers,rows):
    lines.extend(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"])
    for row in rows:
        lines.append("| "+" | ".join(f"{v:.3f}" if isinstance(v,float) else str(v) for v in row)+" |")
    lines.append("")
all_stats={a["metric"]:a for a in summary if a["group"]=="all"}
s=all_stats["percent"]
paragraph(f"I timed the two plans at h=2 on 24 previously recorded decisions across six seed/checkpoint combinations. Using two branches saved a median {s['median']:.3f}% per pair and {s['aggregate_percent']:.3f}% across all timed arms. The two-branch plan was faster in {sum(p['difference']>0 for p in pairs)}/24 pairs, slower in {s['negative_pairs']}, and equal in {sum(p['difference']==0 for p in pairs)}. The median differs from the earlier four-pair result (29.3192%) by {s['median']-29.3192:+.3f} percentage points. Repeating decisions on one device gives no independent evidence of speed on other workloads.")
paragraph('![Paired execution times](timing_pairs.png)')
table(['Measure', 'Mean', 'Median', 'Sample SD', 'Minimum', 'Maximum'],[[k]+[a[v] for v in ("mean","median","sample_sd","minimum","maximum")] for k,a in all_stats.items()])
paragraph('F uses three branches and R uses two. Times are in seconds. I calculated the paired difference as F−R and percentage saving as 100(F−R)/F. The aggregate saving uses the totals of the F and R times.')
table(['Pair', 'Decision', 'Seed/step', 'Order', 'F (s)', 'R (s)', 'F−R (s)', 'Saving (%)'],[[p["pair"],p["decision"],f"{p['seed']}/{p['step']}",p["order"],p["F"],p["R"],p["difference"],p["percent"]] for p in pairs])
table(['Group', 'Pairs', 'Median (%)', 'Aggregate (%)', 'Min (%)', 'Max (%)'],[[a["group"],a["n"],a["median"],a["aggregate_percent"],a["minimum"],a["maximum"]] for a in summary if a["metric"]=="percent"])
paragraph('I included the first cold F arm without a warm-up run. The exclude_first row omits that entire pair. Each checkpoint had two FR pairs and two RF pairs. These comparisons describe the observed order effects; they do not separate device temperature, background activity or caching.')
elapsed=read("receipt.json")["elapsed_seconds"]
primary=sum(a["inclusive"] for a in arms if a["h"]==2)
optional=sum(a["inclusive"] for a in arms if a["h"]<2)
paragraph(f"## Session and counters\n\nI used one worker with MPS, FP32, macOS 27.2 arm64, PyTorch 2.15.0, four CPU threads and CPU fallback disabled. Setup from supervisor launch took {setup:.3f} s, the 48 primary arms took {primary:.3f} s, the 12 short-horizon arms took {optional:.3f} s, and between-arm work, comparisons, recording and shutdown accounted for the remaining {elapsed-setup-primary-optional:.3f} s. The session used {elapsed:.3f} s of the 1,800 s budget. My original estimate of about 377 s covered the entire session. I did not measure energy or monetary cost.")
paragraph('I timed each arm from before hashing and reading the checkpoint until after the final state check and raw JSON fsync. The end_arm hash of that file and the paired comparison fall outside the arm timer. I synchronized MPS around workflow phases. Mean seconds per arm appear below. workflow_residual includes checks and counters inside the workflow; wrapper_residual covers the surrounding work.')
primary_groups=[[a for a in arms if a["plan"]==plan and a["h"]==2] for plan in ("F","R")]
table(['Phase (s)', 'F', 'R'],[[k]+[mean(a[k] for a in group) for group in primary_groups] for k in [*phases,"workflow_residual","wrapper_residual","inclusive"]])
paragraph('Nested counters are included in their parent phases. The update counters cover all updates, including context; the evaluation counter is part of validation.')
table(['Nested counter (s)', 'F', 'R'],[[k]+[mean(a[k] for a in group) for group in primary_groups] for k in row if k.startswith("nested")])
paragraph('I sampled memory after synchronization at the end of each arm. The table gives minimum and maximum MiB. RSS is the persistent process high-water mark to that point. MPS current and driver values are snapshots; they do not identify per-branch peaks or savings.')
table(["Plan/h","RSS","MPS current","MPS driver"],[[f"{plan}/{h}"]+[f"{min(a[k] for a in arms if a['plan']==plan and a['h']==h)/2**20:.1f}–{max(a[k] for a in arms if a['plan']==plan and a['h']==h)/2**20:.1f}" for k in raw["memory"]] for plan,h in [("F",2),("R",2),("R",0),("R",1)]])
paragraph('## Panel size and continuation horizon\n\nFor panels of 1, 6, 12 and 24 decisions I added setup once to the first N arm times in the same mixed session. I did not time separate cold sessions at those sizes. For 50–1,000 decisions I projected setup + N × mean arm time on the same hardware, assuming serial execution, the same case mix, h=2, 256 validation images, and constant mean arm time. Both plans use the same setup. I excluded parallel execution, creation of new checkpoints and the overhead of comparing the plans. The range assumes every arm ran at the fastest or slowest observed time; it describes scenarios rather than statistical uncertainty.')
table(['N', 'Plan', 'Basis', 'Time including setup (s)', 'Decisions/min', 'Observed minus model (s)', 'Scenario range (s)'],[[a["n"],a["plan"],a["kind"],a["total"],a["decisions_per_minute"],a["observed_minus_model"] if a["kind"]=="prefix" else "—",f"{a['min_arm_scenario']:.1f}–{a['max_arm_scenario']:.1f}"] for a in scales])
paragraph('I replayed the first six decisions with the same two-branch plan at h=0 and h=1. Their h=2 references were already in the primary panel. Work counts are per arm. The last column sums inclusive arm times for that row.')
table(['Plan/h', 'Arms', 'Branches', 'Updates', 'Training presentations', 'Validation evaluations', 'Mean (s)', 'Total (s)'],[[f"{plan}/{h}",len(g),len(read("raw/"+g[0]["key"]+".json")["branches"]),*[g[0][k] for k in ("optimizer_updates","processed_samples","validation_samples")],mean(a["inclusive"] for a in g),sum(a["inclusive"] for a in g)] for plan,h,limit in [("F",2,24),("R",2,24),("R",0,6),("R",1,6),("R",2,6)] for g in [[a for a in arms if a["plan"]==plan and a["h"]==h and int(a["key"][:2])<=limit]]])
paragraph('Source tables: [arms and phases](timing_arms.csv), [pairs](timing_pairs.csv), [group statistics](timing_summary.csv) and [scaling](timing_scaling.csv). I measured [CPU archive and rule analysis](offline_timing.csv) separately. I used the completed [ledger](live/ledger.jsonl), [paired results](live/pairs.json), raw arm files and [supervisor receipt](live/receipt.json) for this analysis.')
(ROOT/"PERFORMANCE_AND_SCALING.md").write_text("\n".join(lines)+"\n")
