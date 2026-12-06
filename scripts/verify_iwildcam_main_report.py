"""Cross-check derived report tables against previously audited per-arm raw records."""
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image
from verify_iwildcam_main import ROOT, ORDER, load, records, require, sha, store

A = ROOT / 'analysis'
V = ROOT / 'verification'


def table(name):
    with (A / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def close(actual, expected):
    require(math.isclose(float(actual),expected,rel_tol=1e-8,abs_tol=1e-9),f'{actual} ≠ {expected}')


def audit():
    run_keys = {(str(seed),arm) for arm,seed in ORDER}
    verified = {(s,a):load(V/f'{a}_{s}.json') for s,a in run_keys}
    logs = {(s,a):list(records(ROOT/f'seed{s}'/a/'events.jsonl')) for s,a in run_keys}
    sums = defaultdict(float)
    for r in load(ROOT/'attempt_receipts.json'):
        sums[str(r['seed']),r['arm']] += r['active_seconds']
    tags = {(s,a,e['tag']):e for (s,a),log in logs.items() for e in log}
    metrics={'top1':'top1_accuracy','macro_f1':'macro_f1','macro_recall':'macro_recall','ce':'cross_entropy'}
    curves = table('curves')
    keys = {(r['seed'],r['arm'],r['tag'],r['split']) for r in curves}
    require(len(keys)==len(curves)==len(tags)*2,'Complete curves')
    for r in curves:
        e=tags[r['seed'],r['arm'],r['tag']]
        for k,orig in metrics.items():
            close(r[k],e['scores'][r['split']][orig])
        for k in ('epoch','samples','steps','available_seconds'):
            close(r[k],e[k])
    passed={}
    for r in table('paired'):
        s,a,split=r['seed'],r['arm'],r['split']
        final, base = (verified[s,key]['final_metrics'][split] for key in (a,'full'))
        ds=[100*(final[metrics[k]]-base[metrics[k]]) for k in ('top1','macro_f1','macro_recall')]
        saved = 100*(1-sums[s,a]/sums[s,'full'])
        for k,d in zip(('top1','macro_f1','macro_recall'),ds):
            close(r[k+'_delta_pp'],d)
        close(r['time_saving_pct'],saved)
        if split=='val':
            ok=ds[0]>=-1 and ds[1]>=-.10 and ds[2]>=-.10 and saved>=10
            require(str(ok)==r['practical_success'],'Gate decision')
            passed[s,a]=ok
    for r in table('aggregate'):
        if r['split']=='val':
            require(str(all(passed[s,r['arm']] for s in ('302','303')))==r['pass_in_both_seeds'],'Combined gate')
    targets=table('time_to_target')
    for r in targets:
        s,a=r['seed'],r['arm']
        threshold=verified[s,'full']['final_metrics']['val']['top1_accuracy']-.01
        close(r['target'],threshold)
        matches=[e['scores']['val']['top1_accuracy']>=threshold for e in logs[s,a]]
        times=[e['available_seconds'] for e in logs[s,a]]
        i=next((i for i,ok in enumerate(matches) if ok),None)
        j=next((j for j in range(1,len(times)) if matches[j] and matches[j-1]),None)
        require((i is not None)==(r['status']=='reached'),'First-hit status')
        for k,index in [('first_seconds',i),('prior_seconds',i-1 if i else None),('sustained_observation_seconds',j)]:
            if index is None:
                require(r[k]=='','Censoring')
            else:
                close(r[k],times[index])
        close(r['last_observation_seconds'],times[-1])
    budgets=table('matched_budgets')
    for r in budgets:
        x='samples' if r['axis']=='samples' else 'available_seconds'
        bound=float(r['budget'])
        e=[e for e in logs[r['seed'],r['arm']] if e[x]<=bound][-1]
        require(r['tag']==e['tag'],'Wrong ceiling checkpoint')
        close(r['actual'],e[x]); close(r['slack'],bound-e[x])
        close(r['top1'],e['scores']['val']['top1_accuracy']); close(r['macro_f1'],e['scores']['val']['macro_f1'])
    pairs=table('exact_sample_pairs')
    grouped=defaultdict(list)
    for (s,a,t),e in tags.items():
        grouped[s,e['samples']].append((a,t))
    allpairs={(s,n,frozenset((u,v))) for (s,n),p in grouped.items()
               for u,v in itertools.combinations(p,2) if u[0]!=v[0]}
    found=set()
    for r in pairs:
        s=r['seed']; n=int(r['samples'])
        u,v=(r['arm_a'],r['tag_a']),(r['arm_b'],r['tag_b'])
        ea,eb=tags[s,*u],tags[s,*v]
        require(ea['samples']==eb['samples']==n,'Pair sample alignment')
        require(str(ea['steps']==eb['steps'])==r['equal_updates'],'Update alignment')
        for k,m in [('top1','top1_accuracy'),('macro_f1','macro_f1')]:
            close(r[k+'_delta_b_minus_a_pp'],100*(eb['scores']['val'][m]-ea['scores']['val'][m]))
        found.add((s,n,frozenset((u,v))))
    require(found==allpairs and len(found)==len(pairs),'Missing or repeated exact pair')
    graphs={}
    for p in A.glob('*.png'):
        with Image.open(p) as im:
            im.load()
            require(im.width>=500 and im.height>=400 and im.convert('L').getextrema()[0]<100,'Invalid plot')
            graphs[p.name]=dict(size=im.size,sha256=sha(p))
    require(len(graphs)==4,'Missing plot')
    receipt=dict(status='passed',verified_arms=len(verified),epochs=140,validation_events=len(tags),
                 split_prediction_evaluations=len(curves),sample_predictions=sum(int(r['n']) for r in curves),
                 training_samples=sum(d['samples'] for d in verified.values()),
                 optimizer_steps=sum(d['updates'] for d in verified.values()),
                 practical_passes=[dict(seed=s,arm=a) for (s,a),ok in sorted(passed.items()) if ok],
                 observed_budgets=len(budgets),exact_sample_pairs=len(pairs),target_results=len(targets),
                 right_censored=sum(r['status']=='right_censored' for r in targets),
                 verified_plots=graphs,report_sha256=sha(A/'REPORT.md'),manifest_sha256=sha(A/'analysis_manifest.json'))
    receipt['both_seed_passes']=sorted({a for s,a in passed if passed[s,a] and passed['303' if s=='302' else '302',a]})
    store(V/'final_report_audit.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    audit()
