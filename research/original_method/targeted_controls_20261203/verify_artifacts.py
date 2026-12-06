"""Independent CPU-only checks on frozen allocation, traces, interventions and held-out scores."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[2]
POOL = ROOT / 'results/iwildcam_pilot/pool'
SEEDS = (511, 512)
ROLES = ('target', 'similar', 'dissimilar', 'replacement')
TOL = 2e-6


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def as_hash(inputs):
    h = hashlib.sha256()
    h.update(b'list')
    for sid in inputs:
        h.update(repr(sid).encode() + b'\0')
    return h.hexdigest()


def validate_metrics(labels, preds, loss, ref, branch=False):
    assert np.isfinite(loss).all()
    scores = np.array([[sum((preds[labels == k] == k)),sum(labels == k),sum(preds == k)]
                       for k in range(182)])
    tp, true, predicted = scores.T
    expected = (loss.mean(), tp.sum()/len(labels), (2*tp/np.maximum(1,true+predicted)).mean(),
                (tp/np.maximum(1,true)).mean())
    names = ('ce' if branch else 'cross_entropy','top1' if branch else 'top1_accuracy','macro_f1','macro_recall')
    for name,x in zip(names,expected):
        assert abs(x - ref[name]) < TOL, (name,x,ref[name])


def audit(complete):
    alloc = read(DIR/'allocation.json')
    evidence = read(DIR/'evidence.json')
    for source,digest in read(DIR/'frozen_control_sources.json').items():
        assert sha(ROOT/source)==digest
    for source,digest in evidence['evidence_hashes'].items():
        assert sha(ROOT/source)==digest
    if (DIR/'frozen_diagnostic_source.json').exists():
        assert sha(DIR/'branch_worker.py') == read(DIR/'frozen_diagnostic_source.json')['branch_worker.py']
    pool = read(POOL/'pool.json')['sample_ids']
    assert len(set(pool))==len(pool)==10000 and sha(POOL/'pool.json')==evidence['ordered_pool_file_sha256']
    validation = {'id_val':{}, 'val':{}}
    with (ROOT/'data/iwildcam-wilds-v2/metadata.csv').open() as stream:
        for i,r in enumerate(csv.DictReader(stream)):
            if r['split'] in validation:
                validation[r['split']][f"iwildcam:2.0:{r['split']}:{i}"]=(int(r['y']), r['filename'])
    expected_val = sorted(validation['val'], key=lambda x:hashlib.sha256(('fixed-ood-256-v1:'+x).encode()).digest())[:256]
    assert [r['id'] for r in alloc['val']]==expected_val
    assert all(validation['val'][r['id']]==(r['label'],r['filename']) for r in alloc['val'])
    yval = np.array([r['label'] for r in alloc['val']])
    matches={row['name']:row for row in alloc['matches']}
    assert len(matches)==len({r['sequences']['target'] for r in matches.values()})==4
    pat = {role_id for m in matches.values() for role_id in m['ids'].values()}
    assert len(pat)==16
    initialized, control_checks, traces = {}, [], {}
    for seed in SEEDS:
        for arm in ('fixed','refreshed','orderdp'):
            d = DIR/'controls'/f'seed{seed}'/arm
            if not (d/'result.json').is_file():
                continue
            r = read(d/'result.json')
            assert r['samples']==22500 and r['steps']==177
            assert initialized.setdefault(seed,r['initialization_sha256'])==r['initialization_sha256']
            rng = np.random.RandomState(seed+100)
            memberships = [rng.choice(len(pool),7500,replace=False) for _ in range(3)]
            trace=lines(d/'batches.jsonl')
            assert [b['step'] for b in trace]==list(range(1,178))
            for ep in range(1,4):
                selected=read(d/f'selection_{ep}.json')
                ordered = sorted(selected,key=lambda sid:hashlib.sha256(f'order:{seed}:{ep-1}:{sid}'.encode()).digest())
                raw=[b for b in trace if b['epoch']==ep]
                assert selected==ordered==[i for b in raw for i in b['ids']]
                assert set(selected)<=set(pool) and len(set(selected))==7500
                assert [len(b['ids']) for b in raw]==[128]*58+[76]
                if arm!='orderdp':
                    sample=memberships[ep-1 if arm=='refreshed' else 0]
                    assert set(selected)=={pool[i] for i in sample}
                for split,official in validation.items():
                    with np.load(d/f'epoch_{ep}_{split}.npz') as pred:
                        ids=pred['sample_ids'].tolist()
                        assert ids==list(official)
                        assert pred['targets'].tolist()==[official[i][0] for i in ids]
                        validate_metrics(pred['targets'],pred['predictions'],pred['losses'],r['epochs'][ep-1][split])
            if arm=='fixed':
                for step in (59,118,177):
                    assert sha(d/f'checkpoint_{step}.pt')==read(d/f'checkpoint_{step}.sha256.json')['sha256']
                traces[seed]=trace
            control_checks.append((seed,arm))
    ctrl_e1={}
    for seed in SEEDS:
        if (seed,'fixed') in control_checks and (seed,'refreshed') in control_checks:
            base=DIR/'controls'/f'seed{seed}'
            with np.load(base/'fixed/epoch_1_val.npz') as a,np.load(base/'refreshed/epoch_1_val.npz') as b:
                ctrl_e1[seed]=float(np.max(np.abs(a['losses']-b['losses'])))
    for c in alloc['cells']:
        assert len(c['background'])==len(set(c['background']))==510 and not (set(c['background'])&pat)
        assert set(c['background'])<=set(pool)
        for v in alloc['cells']:
            if v['seed']==c['seed'] and v['matching']==c['matching']:
                assert v['background']==c['background'] and v['aug_salt']==c['aug_salt']
    assert len(alloc['cells'])==13
    branches=DIR/'branches'
    reserve=lines(DIR/'branch_updates.jsonl') if (DIR/'branch_updates.jsonl').exists() else []
    assert len(reserve)<=320
    assert [x['reservation'] for x in reserve]==list(range(1,len(reserve)+1))
    checked=0
    outcomes={}
    for c in alloc['cells']:
        seed,step,name=c['seed'],c['step'],c['matching']
        bg=c['background']; ids=matches[name]['ids']
        assert len({tuple(ca) for ca in c['order']})==6
        for ctx,act in c['order']:
            tag=f'{seed}_{step}_{name}_{ctx}_{act}'
            f=branches/(tag+'.json')
            if not f.exists():
                continue
            data=read(f); up=data['updates']
            source=read(branches/f'source_{seed}_{step}.json')
            assert data['source_sha256']==source['sha256'] and data['restoration_hashes']==source['digests']
            assert len(up)==data['horizon']==4
            batches=[[ids[ctx]]+bg[:127],([] if act=='omit' else [ids['target' if act=='process' else 'replacement']])+bg[127:254],bg[254:382],bg[382:510]]
            for i,(u,batch) in enumerate(zip(up,batches)):
                assert u['ordered_ids_sha256']==as_hash(batch) and u['denominator']==u['batch_size']==len(batch)
                res=reserve[u['reservation']-1]
                assert (res['tag'],res['local_update'])==(tag,i+1)
            for role in ROLES:
                hist=data['histories'][role]
                use=[(b['step'],b['losses'][b['ids'].index(ids[role])]) for b in traces[seed][:step] if ids[role] in b['ids']]
                assert hist['count']==len(use)
                assert use and hist['last_step']==use[-1][0] and np.isclose(hist['last_loss'],use[-1][1])
                assert hist['age_at_action']==step+1-use[-1][0]
            with np.load(f.with_suffix('.npz')) as pred:
                assert np.array_equal(pred['y'],yval)
                validate_metrics(pred['y'],pred['pred'],pred['ce'],data['scores'],True)
                for stage in ['initial','after_1','after_2','after_3','after_4']:
                    assert any(k.startswith(stage+'/') and k.endswith('running_mean') for k in pred.files)
                outcomes[(seed,step,name,ctx,act)]=float(pred['ce'].mean())
            checked+=1
    deltas={}
    for c in alloc['cells']:
        key=(c['seed'],c['step'],c['matching'])
        if all((*key,ctx,a) in outcomes for ctx,a in c['order']):
            o=[outcomes[(*key,i,'omit')]-outcomes[(*key,i,'process')] for i in ('similar','dissimilar')]
            deltas[str(key)]=o+[o[0]-o[1]]
    ledger=read(DIR/'budget.json')
    totals=defaultdict(float)
    for e in ledger['events']:
        if 'end' in e: totals[e['phase']]+=e['end']-e['start']
    assert totals['controls']<=2700 and totals['diagnostics']<=1800
    if complete:
        assert len(control_checks)==6 and len(outcomes)==checked==78 and len(reserve)==312 and len(deltas)==13
        assert all('end' in e for e in ledger['events'])
    return dict(status='verified_complete' if complete else 'partial',controls=control_checks,
                epoch1_paired_max_abs_ce_per_example=ctrl_e1,branch_cells=len(deltas),branches=checked,
                charged_updates=len(reserve),complete_event_seconds=dict(totals),contrasts_sim_dis_difference=deltas)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--complete',action='store_true')
    args=p.parse_args()
    checks=audit(args.complete)
    if args.complete:
        (DIR/'independent_verification.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks))
