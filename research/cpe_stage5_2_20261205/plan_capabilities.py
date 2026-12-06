"""Independent, CPU-only checks of primary stage 5.2 arm receipts."""
import csv
import json
import math
import sys
from statistics import median
from pathlib import Path

BASE = Path(__file__).resolve().parent
PLAN = json.loads((BASE / "manifest.json").read_text())
sys.path.insert(0, str(BASE.parents[1]))
from cpe.metrics import analyze

ABSOLUTE = ("L_full", "O_A", "O_B", "R", "O_selected", "O_oracle")
INPUTS = ("ids", "targets", "slots", "augment_sha256", "denominator", "batch_size", "learning_rates")


def mean(xs):
    return math.fsum(xs) / len(xs)


def write(name, rows):
    with (BASE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def sign(x):
    return (x > 0) - (x < 0)


def measure(record, spec, arm):
    result, branches = record["result"], record["branches"]
    selected = min(spec["candidates"], key=lambda k: (spec["candidates"][k]["loss"], spec["candidates"][k]["id"]))
    expected = [n for n in spec["branch_order"] if arm == "F" or n != "full"]
    assert list(branches) == result["executed_branches"] == result["plan"]["planned_branches"] == expected
    assert result["plan"]["requested_metrics"] == PLAN["metrics_" + arm]
    assert record["selected"] == result["selected"] == selected == spec["selected"]
    assert result["selected_id"] == spec["candidates"][selected]["id"]
    assert record["candidates"] == spec["candidates"] and record["source_sha256"] == spec["checkpoint_sha256"]
    calls = [["restore", "context", 0], ["update", "context", 128]]
    losses = {}
    for n in expected:
        br = branches[n]
        assert br["pre_action"] == record["branch_point"]
        assert br["validation_ids"] == record["val_ids"] and len(set(record["val_ids"])) == len(br["ce"]) == 256
        assert br["eval_mode"] and br["y"] == record["val_y"] and br["val_pixel_sha256"] == record["pixels"]
        assert all(math.isfinite(v) and v >= 0 for v in br["ce"])
        losses[n] = mean(br["ce"])
        assert abs(losses[n] - br["scores"]["ce"]) <= 1e-12
        calls.append(["restore", n, 0])
        for j,u in enumerate(br["updates"]):
            size = 127 if j == 0 and n.startswith("omit") else 128
            assert size == len(u["ids"]) == u["batch_size"] == u["denominator"]
            calls.append(["update", n, size])
        assert len(br["updates"]) == 3
        calls.append(["validate", n, 256])
    assert calls == record["calls"]
    counters = {k:sum((1 if k=="optimizer_updates" else v) for op,n,v in calls if op==operation)
                for k,operation in (("optimizer_updates","update"),("processed_samples","update"),("validation_samples","validate"))}
    assert all(result["costs"][k] == v for k,v in counters.items())
    a,b = losses["omit_A"], losses["omit_B"]
    c,o = (a,b) if selected == "A" else (b,a)
    gain, oracle = (o-c)/2, abs(b-a)/2
    oracle_choice = "A" if a < b else "B" if b < a else "tie"
    metrics = dict(L_omit_A=a,L_omit_B=b,G_rule=gain,G_oracle=oracle,regret=c-min(a,b),
                   absolute_choice_difference=abs(a-b),oracle_choice=oracle_choice,
                   correct=int(selected==oracle_choice) if oracle else None,fraction=gain/oracle if oracle else None)
    if arm == "F":
        full = losses["full"]
        costs = (a-full,b-full)
        metrics.update(L_full=full,O_A=costs[0],O_B=costs[1],R=mean(costs),O_selected=c-full,O_oracle=min(costs))
        category = {(1,1):"both_harmed",(-1,-1):"both_helped",(1,-1):"opposite",(-1,1):"opposite",
                    (0,0):"both_zero"}.get(tuple(sign(x) for x in costs),"one_zero")
    else:
        metrics.update(dict.fromkeys(ABSOLUTE))
        category = ""
    errs = []
    for k,v in metrics.items():
        if isinstance(v,float):
            errs.append(abs(result[k]-v))
            assert errs[-1] <= 1e-12, (record["key"],k,result[k],v)
        else:
            assert result[k] == v
    return dict(panel=spec["panel"],decision=spec["decision"],arm=arm,selected=selected,
                selected_id=result["selected_id"],**metrics,absolute_category=category,
                full_callbacks=sum(n=="full" for _,n,_ in calls),**counters,max_cpe_math_error=max(errs))


def summarise(rows):
    eligible = [r for r in rows if r["G_oracle"]]
    n = len(rows)
    numer,denom = (math.fsum(r[k] for r in rows) for k in ("G_rule","G_oracle"))
    return dict(n=n,correct=sum(r["correct"] for r in eligible),eligible=len(eligible),ties=n-len(eligible),
                accuracy=mean([r["correct"] for r in eligible]) if eligible else None,
                G=mean([r["G_rule"] for r in rows]),g=mean([r["G_oracle"] for r in rows]),
                regret=mean([r["regret"] for r in rows]),mean_ratio=mean([r["fraction"] for r in eligible]) if eligible else None,
                ratio_of_sums=numer/denom if denom else None,sum_G=numer,sum_g=denom)


def compare(f,r,spec):
    for k in ("source","branch_point","context","pixels","order","selected","candidates","val_ids","val_y"):
        if k=="context":
            assert all(f[k][x]==r[k][x] for x in INPUTS)
        else:
            assert f[k]==r[k]
    rows = []
    for n in ("omit_A","omit_B"):
        p,q=f["branches"][n],r["branches"][n]
        assert p["validation_ids"] == q["validation_ids"] and p["y"]==q["y"]
        assert p["val_pixel_sha256"]==q["val_pixel_sha256"]
        for u,v in zip(p["updates"],q["updates"]):
            assert all(u[k]==v[k] for k in INPUTS)
        for j,(u,v) in enumerate(zip(p["updates"],f["branches"]["full"]["updates"])):
            keep=[i for i,x in enumerate(v["ids"]) if j or x!=spec["candidates"][n[-1]]["id"]]
            assert all(u[k]==[v[k][i] for i in keep] for k in ("ids","slots","targets","augment_sha256"))
        a,b=p["ce"],q["ce"]
        errors=[abs(y-x) for x,y in zip(a,b)]
        violations=sum(e>2e-5+2e-5*abs(x) for e,x in zip(errors,a))
        assert not violations and abs(mean(b)-mean(a))<=2e-5
        rows.append(dict(panel=spec["panel"],decision=spec["decision"],branch=n,n=len(a),max_abs=max(errors),
                         mean_signed=mean(b)-mean(a),mean_abs=mean(errors),max_rel=max((e/abs(x) for e,x in zip(errors,a) if x),default=None),
                         zero_reference=a.count(0),violations=violations))
    return rows


def main():
    arms,comp,loo,summ=[],[],[],[]
    cpe_rows = {}
    audit = []
    equivalence = []
    absolute = []
    for s in PLAN["pairs"]:
        records={k:json.loads((BASE/"live/raw"/f"{s['pair']:02}_{s['decision']}_{k}.json").read_text()) for k in "FR"}
        f,r=[measure(records[k],s,k) for k in "FR"]
        arms.extend((f,r))
        for k in "FR":
            cpe_rows[(s["decision"], k)] = records[k]["result"]
        comp.extend(compare(records["F"],records["R"],s))
        for k in ("selected_id","correct","fraction","oracle_choice"):
            assert f[k]==r[k]
        assert sign(f["G_rule"])==sign(r["G_rule"])
        assert all(abs(f[k]-r[k])<=tol for k,tol in (("G_rule",2e-5),("G_oracle",2e-5),("regret",4e-5),("absolute_choice_difference",4e-5)))
        metric_row = dict(panel=s["panel"],decision=s["decision"],near_tie_F=int(f["absolute_choice_difference"]<=4e-5),
                          near_tie_R=int(r["absolute_choice_difference"]<=4e-5),exact_tie=int(f["G_oracle"]==0),
                          sign_reversal=int(sign(f["G_rule"])*sign(r["G_rule"])==-1))
        for k in ("L_omit_A","L_omit_B","G_rule","G_oracle","regret","absolute_choice_difference","fraction"):
            x,y=f[k],r[k]
            metric_row[k+"_abs"]=abs(x-y) if x is not None else None
            metric_row[k+"_rel"]=abs(x-y)/abs(x) if x else None
            metric_row[k+"_zero_reference"]=int(x==0)
        equivalence.append(metric_row)
    for panel in ("original_18","later_6","all_24"):
        for arm in "FR":
            rr=[r for r in arms if r["arm"]==arm and (r["panel"]==panel or panel=="all_24")]
            if arm=="F":
                absolute.append(dict(panel=panel,n=len(rr),**{k:mean([r[k] for r in rr]) for k in ABSOLUTE},
                                     **{c:sum(r["absolute_category"]==c for r in rr) for c in
                                        ("both_harmed","both_helped","opposite","one_zero","both_zero")}))
            stats = summarise(rr)
            summ.append(dict(panel=panel,arm=arm,**stats))
            shared = ["L_omit_A","L_omit_B","G_rule","G_oracle","absolute_choice_difference","oracle_choice","correct","regret","fraction"]
            aggregate_keys = dict(n="n",scored="eligible",correct="correct",accuracy="accuracy",sum_G="sum_G",sum_g="sum_g",
                                  mean_G="G",mean_g="g",mean_regret="regret",mean_ratio="mean_ratio",ratio_of_sums="ratio_of_sums")
            request = (list(ABSOLUTE) if arm=="F" else []) + shared + list(k for k in aggregate_keys if k not in shared) + ["decision_loo"]
            report = analyze([cpe_rows[(r["decision"],arm)] for r in rr], metrics=request)
            errors=[]
            def check(x,y):
                if x is None or y is None:
                    assert x is y
                else:
                    errors.append(abs(x-y))
                    assert errors[-1]<=1e-12
            for k,v in aggregate_keys.items():
                check(report["aggregate"][k],stats[v])
            for item in report["decision_summary"]:
                vals = [r[item["field"]] for r in rr if r[item["field"]] is not None]
                for key,val in dict(n=len(vals),mean=mean(vals),median=median(vals),minimum=min(vals),maximum=max(vals),
                                    positive=sum(v>0 for v in vals),negative=sum(v<0 for v in vals),zero=vals.count(0)).items():
                    check(item[key],val)
            by_id={r["excluded"]:r for r in report["decision_loo"]}
            assert set(by_id)=={r["decision"] for r in rr}
            for omit in rr:
                sub=[r for r in rr if r is not omit]
                substats=summarise(sub)
                loo.append(dict(panel=panel,arm=arm,excluded=omit["decision"],**substats))
                for key,val in by_id[omit["decision"]].items():
                    if key!="excluded":
                        check(val,substats[aggregate_keys[key]])
            audit.append(dict(panel=panel,arm=arm,live_request=" ".join(PLAN["metrics_"+arm]),
                              analysis_request=" ".join(request),numeric_cells=len(errors),max_error=max(errors)))
    for name,rows in (("plan_absolute.csv",absolute),("plan_metric_equivalence.csv",equivalence),("plan_cpe_audit.csv",audit),("plan_decisions.csv",arms),("plan_ce_equivalence.csv",comp),("plan_loo.csv",loo),("plan_panel.csv",summ)):
        write(name,rows)


if __name__ == "__main__":
    main()
