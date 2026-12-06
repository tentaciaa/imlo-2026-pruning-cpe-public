"""Offline paired, nested-slice analysis. Read only frozen archive endpoints."""
import csv
import hashlib
import json
import os
import sys
from time import perf_counter
from pathlib import Path
from statistics import fmean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from cpe.workflow import Candidate, last_observed_loss

SIZES = (32, 64, 128, 256)
PANELS = [
    ("original_18", ROOT / "research/original_method/ayni_karar_20261203", "allocation.json"),
    ("later_6", ROOT / "research/cpe_stage4_20261204", "panel_allocation.json"),
]


def write(name, rows):
    with (HERE / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_panel(folder, allocation_name, ids):
    allocation = json.loads((folder / allocation_name).read_text())
    decisions = allocation["decisions"]
    keys = [d["decision_id"] for d in decisions]
    choices = [d["selected"] for d in decisions]
    for d in decisions:
        candidates = tuple(Candidate(d["candidates"][k]["id"], d["candidates"][k]["loss"]) for k in "AB")
        assert last_observed_loss(candidates) == d["candidates"][d["selected"]]["id"]
    differences, labels, observations = [], None, []
    for key, selected in zip(keys, choices):
        raw = json.loads((folder / "raw" / (key + ".json")).read_text())
        assert raw.get("result", raw)["selected"] == selected
        order = np.argsort(raw["val_ids"])
        assert list(np.asarray(raw["val_ids"])[order]) == ids
        a, b = (raw["branches"]["omit_" + k] for k in "AB")
        assert a["y"] == b["y"]
        y = np.array(a["y"])[order]
        assert labels is None or np.array_equal(labels, y)
        labels = y
        left, right = (np.array(branch["ce"])[order] for branch in (a,b))
        diff = (right - left) if selected == "A" else (left - right)
        differences.append(diff)
        for uid, label, ca, cb, delta in zip(ids,y,left,right,diff):
            observations.append(dict(decision=key, id=uid, label=label, selected=selected,
                                     ce_A=ca, ce_B=cb, opposite_minus_selected=delta))
    return keys, choices, np.array(differences), labels, observations


def ratio(gain, opportunity):
    return gain.sum()/opportunity.sum() if opportunity.sum() else None


def rank_changes(original, subset):
    left, right = np.triu_indices(len(original), k=1)
    x, y = np.sign(original[left]-original[right]), np.sign(subset[left]-subset[right])
    return int(sum(x*y < 0)), int(sum((x != y) & (x*y == 0))), len(x)


def analyze_slice(panel, keys, choices, diff, y, seed, order, n, details, ranks, summary, loo):
    ref = diff.mean(axis=1)
    ix = order[:n]
    gap = ref.copy() if n == 256 else diff[:,ix].mean(axis=1)
    G, g = gap/2, abs(gap)/2
    opposite = (-diff[:, ix]).mean(axis=1)/2
    assert np.allclose(opposite,-G,rtol=0,atol=1e-12)
    flips = gap*ref < 0
    ties = (np.sign(ref) != np.sign(gap)) & ((ref==0) | (gap==0))
    penalty = abs(ref)*flips
    small = abs(ref)<=0.001
    prefix = dict(panel=panel, seed=seed, n=n)
    def avg(arr, mask):
        return float(np.mean(arr[mask])) if np.any(mask) else None
    for j,key in enumerate(keys):
        details.append(dict(**prefix,decision=key,selected=choices[j],gap=gap[j],gap256=ref[j],
                            strict_reversal=int(flips[j]),tie_changed=int(ties[j]),penalty256=penalty[j],
                            G=G[j],g=g[j],regret=g[j]-G[j],opposite_G=opposite[j],near_zero=int(small[j]),
                            gap_signed_error=gap[j]-ref[j],gap_abs_error=abs(gap[j]-ref[j]),
                            gap_relative_abs_error=abs((gap[j]-ref[j])/ref[j]) if ref[j] else None))
    rev,tie,npairs = rank_changes(ref,gap)
    ranks.append(dict(**prefix,pairs=npairs,reversed=rev,tie_changed=tie))
    oracle_ratio = ratio(G,g)
    counts=np.unique(y[ix],return_counts=True)[1]
    summary.append(dict(**prefix,decisions=len(keys),flips=int(sum(flips)),tie_changes=int(sum(ties)),
                        reversal_rate=flips.mean(),penalty256=penalty.mean(),
                        penalty_on_flip=avg(penalty,flips),mean_G=G.mean(),mean_g=g.mean(),
                        ratio_of_sums=oracle_ratio,ratio256=ratio(ref,abs(ref)),
                        gap_mae=abs(gap-ref).mean(),gap_bias=(gap-ref).mean(),
                        near_zero=int(small.sum()),near_reversal_rate=avg(flips,small),
                        other_reversal_rate=avg(flips,~small),classes=len(counts),min_class_count=min(counts),
                        singleton_classes=int(sum(counts==1))))
    for j,key in enumerate(keys):
        keep=np.arange(len(keys))!=j
        loo.append(dict(**prefix,excluded=key,ratio_of_sums=ratio(G[keep],g[keep]),reversal_rate=flips[keep].mean(),
                        mean_G=G[keep].mean(),mean_g=g[keep].mean(),penalty256=penalty[keep].mean()))


def run(ids, frozen_labels, permutations):
    assert len(ids)==len(set(ids))==256 and ids==sorted(ids)
    assert len(permutations)==100
    panels, observations = {}, []
    start=perf_counter()
    for name,folder,allocation in PANELS:
        keys,choices,diff,y,rows=read_panel(folder,allocation,ids)
        observations.extend(dict(panel=name,**row) for row in rows)
        panels[name]=(keys,choices,diff,y)
    read_seconds=perf_counter()-start
    start=perf_counter()
    reuse=[]
    for name,selection in list(panels.items())+[("pooled_24",None)]:
        delta=selection[2].mean(axis=1) if selection else np.vstack([p[2] for p in panels.values()]).mean(axis=1)
        for rule,sign in [("frozen",1),("opposite",-1),("uniform_expectation",0)]:
            G=sign*delta/2
            g=abs(delta)/2
            scored=g>0
            acc=0.5 if sign==0 else np.mean(G[scored]>0)
            recovery=G[scored]/g[scored]
            reuse.append(dict(panel=name,rule=rule,decisions=len(g),scored=int(sum(scored)),accuracy=acc,
                              mean_G=G.mean(),mean_g=g.mean(),mean_regret=(g-G).mean(),mean_ratio=recovery.mean(),
                              ratio_of_sums=ratio(G,g)))
    reuse_seconds=perf_counter()-start
    write("reuse_rules",reuse)
    write("offline_timing",[dict(phase="read_verify_prepare_observations",seconds=read_seconds),
                            dict(phase="aggregate_three_rules_all_panels",seconds=reuse_seconds)])
    orig,later=panels.values()
    assert np.array_equal(orig[3],later[3]) and np.array_equal(orig[3],frozen_labels)
    panels["pooled_24"]=(orig[0]+later[0],orig[1]+later[1],np.vstack((orig[2],later[2])),orig[3])
    details,ranks,summary,loo=[],[],[],[]
    class_rows=[]
    for seed,order in enumerate(permutations):
        assert np.array_equal(np.random.Generator(np.random.PCG64(seed)).permutation(256),order)
        for n in SIZES:
            for label in np.unique(orig[3]):
                class_rows.append(dict(seed=seed,n=n,label=label,count=int(sum(orig[3][order[:n]]==label))))
        for name,(keys,choices,diff,y) in panels.items():
            for n in SIZES:
                analyze_slice(name,keys,choices,diff,y,seed,order,n,details,ranks,summary,loo)
    for name,rows in [("subset_classes",class_rows),("observation_differences", observations),("subset_decisions",[row for row in details if row["panel"]!="pooled_24"]),
                      ("subset_summary",summary),("subset_rank_changes",ranks),("subset_loo",loo)]:
        write(name,rows)
    return summary,details,ranks


def report(summary, details, ranks):
    os.environ.setdefault("MPLCONFIGDIR","/private/tmp/cpe-stage52-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    lines = [
        "# How validation size changes an omission decision",
        "",
        "For each pair of training images, I reconstructed the rule's choice using the last training losses available "
        "at the time. For each validation image, I subtracted the cross-entropy (CE) after skipping the chosen image "
        "from the CE after skipping the other image. A positive mean gap favors the rule. Its gain over a uniform "
        "random choice, G, is half that mean gap. The gain available from the better of the two choices, g, is |G|. "
        "Reversing the choice changes the sign of G and leaves g unchanged.",
        "",
        "I matched the IDs and labels of the same 256 validation images across both branches and decision panels. "
        "For each seed from 0 to 99, I took the first 32, 64, 128 and 256 images of one PCG64 permutation. "
        "These nested subsets let me test how the choice changes within these 256 images. They reuse the same "
        "validation outputs, so the 100 repeats are not independent validation sets.",
        "",
        "I counted a reversal when the subset CE gap and the full 256-image gap had opposite signs. I counted changes "
        "to or from an exact tie separately. For a reversal, I measured its penalty as the absolute gap on all 256 "
        "images; otherwise I assigned zero penalty. I report the original 18 decisions and the later six separately. "
        "Their weights in the pooled results are 18/24 and 6/24.",
        "",
        "| Panel | Images | Reversals / observations | Changes to or from a tie | Mean penalty | Penalty per reversal | Mean absolute gap error | Mean G | Mean g | ΣG/Σg¹ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel,label in [("original_18","Original 18"),("later_6","Later 6"),("pooled_24","Pooled 24")]:
        rates, penalties=[],[]
        for n in SIZES:
            rows=[r for r in summary if r["panel"]==panel and r["n"]==n]
            vals=[r for r in details if r["panel"]==panel and r["n"]==n and r["strict_reversal"]]
            def avg(key):
                return fmean(r[key] for r in rows)
            conditional=f"{fmean(v['penalty256'] for v in vals):.6f}" if vals else "—"
            lines.append(f"| {label} | {n} | {sum(r['flips'] for r in rows)}/{sum(r['decisions'] for r in rows)} | "
                         f"{sum(r['tie_changes'] for r in rows)} | {avg('penalty256'):.6f} | {conditional} | "
                         f"{avg('gap_mae'):.6f} | {avg('mean_G'):.6f} | {avg('mean_g'):.6f} | {avg('ratio_of_sums'):.4f} |")
            rates.append(100*avg("reversal_rate"))
            penalties.append(avg("penalty256"))
        if panel!="pooled_24":
            axes[0].plot(SIZES,rates,"o-",label=label)
            axes[1].plot(SIZES,penalties,"o-",label=label)
    lines += ["","¹ For each seed, I divided total gain by total available gain and then averaged those ratios. "
              "CE gaps and penalties are in nats per image. At n=256, every seed uses the same full validation set.",
              "","The script writes reversal rates and mean penalties to `validation_sensitivity.png` when rerun. "
              "The table above gives the values used in the figure.",
              "","## Close decisions and changes in ranking","",
              "| Panel | Images | Close decisions² | Reversal rate (close) | Reversal rate (other) | Reversed pairs of decisions³ | Classes (min–median–max) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for panel,label in [("original_18","Original 18"),("later_6","Later 6")]:
        for n in SIZES:
            rows=[r for r in summary if r["panel"]==panel and r["n"]==n]
            rank=[r for r in ranks if r["panel"]==panel and r["n"]==n]
            def pct(key):
                values=[r[key] for r in rows if r[key] is not None]
                return f"{100*fmean(values):.1f}%" if values else "—"
            classes=[r["classes"] for r in rows]
            lines.append(f"| {label} | {n} | {rows[0]['near_zero']} | {pct('near_reversal_rate')} | "
                         f"{pct('other_reversal_rate')} | {sum(r['reversed'] for r in rank)}/{sum(r['pairs'] for r in rank)} | "
                         f"{min(classes)}–{np.median(classes):g}–{max(classes)} |")
    lines += ["","² I classified a decision as close when its absolute gap on all 256 images was at most 0.001. "
              "³ I counted a pair of decisions when their ranking by G reversed relative to the 256-image ranking. "
              "The script records ties separately in `subset_rank_changes.csv`.",
              "","## When I can reuse a pair of outcomes","",
              "With the candidates and horizon held fixed, I can score the opposite choice using the same two CE arrays. "
              "This checks the algebra. An independent assessment of another rule would require separate evidence. "
              "Changing the candidates, training context or horizon calls for outcomes measured under those conditions. "
              "I reused stored outcomes for the subset analysis. The original runs had already paid for training and "
              "validation, and I did not time the subset analysis itself.",
              "","When the analysis runs, `observation_differences.csv` contains the two losses per image, and "
              "`subset_decisions.csv` records choices, gap signs, opportunities, regrets and gap errors. Relative "
              "error is undefined at a zero denominator. In `subset_loo.csv` I report how each seed and subset changes "
              "when I leave out one decision. My conclusions apply to the 256 images I examined.",
              "","## How small denominators affect the ratios","",
              "For two choices with g>0, G/g is either +1 or −1. Even a tiny gap can therefore change this ratio by two "
              "when its sign flips. I divided the absolute difference between the subset gap and the full gap by the "
              "absolute full gap. I excluded exact zero denominators from the mean relative error.","",
              "| Panel | Images | Mean relative error (close) | Mean relative error (other) | ΣG/Σg, 5th–95th percentile |",
              "|---|---:|---:|---:|---:|"]
    for panel,label in [("original_18","Original 18"),("later_6","Later 6")]:
        for n in SIZES:
            subset=[r for r in details if r["panel"]==panel and r["n"]==n]
            ratios=[r["ratio_of_sums"] for r in summary if r["panel"]==panel and r["n"]==n]
            errors=[]
            for small in [1,0]:
                values=[r["gap_relative_abs_error"] for r in subset if r["near_zero"]==small and r["gap_relative_abs_error"] is not None]
                errors.append(f"{fmean(values):.2f}" if values else "—")
            low,high=np.quantile(ratios,[.05,.95])
            lines.append(f"| {label} | {n} | {errors[0]} | {errors[1]} | {low:.3f} – {high:.3f} |")
    reuse=list(csv.DictReader((HERE/"reuse_rules.csv").open()))
    times=list(csv.DictReader((HERE/"offline_timing.csv").open()))
    lines.extend(["","## Three rules scored on the same endpoints","",
                  "| Panel | Rule | Decision accuracy | Mean G | Mean regret | Mean G/g | ΣG/Σg |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for r in reuse:
        lines.append(f"| {r['panel']} | {r['rule']} | {float(r['accuracy']):.4f} | {float(r['mean_G']):.6f} | "
                     f"{float(r['mean_regret']):.6f} | {float(r['mean_ratio']):.4f} | {float(r['ratio_of_sums']):.4f} |")
    lines.extend(["","I gave the two candidates equal probability to compute the expected result of random selection "
                  "without another random draw or model run. I checked that reversing the choice negated G on every "
                  "subset for all 24 decisions.",
                  f"Reading the archives, checking IDs, labels and choices, and preparing the arrays took {float(times[0]['seconds']):.6f} s. "
                  f"Summarizing the three rules in memory across all three panels took {float(times[1]['seconds']):.6f} s. "
                  "These are single local CPU measurements; they exclude the original cost of producing the endpoints.",
                  "The script reports class counts in `subset_classes.csv`, including count=0 for classes absent "
                  "from a given subset."])
    with (HERE/"subset_loo.csv").open() as stream:
        loo_full=[r for r in csv.DictReader(stream) if r["n"]=="256" and r["seed"]=="0"]
    lines.extend(["","## Leaving out one decision","",
                  "| Panel | Lowest ΣG/Σg (decision omitted) | Highest ΣG/Σg (decision omitted) |",
                  "|---|---:|---:|"])
    for panel,label in [("original_18","Original 18"),("later_6","Later 6")]:
        rows=[r for r in loo_full if r["panel"]==panel]
        low=min(rows,key=lambda r:float(r["ratio_of_sums"]))
        high=max(rows,key=lambda r:float(r["ratio_of_sums"]))
        lines.append(f"| {label} | {float(low['ratio_of_sums']):.4f} ({low['excluded']}) | {float(high['ratio_of_sums']):.4f} ({high['excluded']}) |")
    lines.extend(["","Leaving out a single decision could change the sign of the opportunity-weighted gain in either panel. "
                  "I kept D11 and S4D02 in the primary analysis with the same per-decision weight as the other cases. "
                  "At n=256 the preference must agree because I use the same images and losses. At smaller sizes the "
                  "images recur across seeds and decisions, so I do not count the observed reversals as independent experiments."])
    for ax,title in zip(axes,("Preference reversals (%)","Mean CE penalty on 256 images (nats/image)")):
        ax.set(xlabel="Number of validation images",ylabel=title,xticks=SIZES)
        ax.grid(axis="y",alpha=.25)
        ax.legend(frameon=False)
    fig.savefig(HERE/"validation_sensitivity.png",dpi=180)
    plt.close(fig)
    (HERE/"SENSITIVITY_AND_REUSE.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    manifest = json.loads((HERE/"manifest.json").read_text())
    source = (HERE/manifest["permutations_file"]).read_bytes()
    assert hashlib.sha256(source).hexdigest() == manifest["permutations_sha256"]
    frozen = json.loads(source)
    assert frozen["sizes"] == list(SIZES) and frozen["seeds"] == list(range(100))
    assert manifest["sensitivity_near_zero"] == 0.001
    summary, details, ranks = run(frozen["canonical_ids"], frozen["labels"], frozen["permutations"])
    report(summary, details, ranks)
