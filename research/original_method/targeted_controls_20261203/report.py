"""Reconstruct endpoints, four-update contrasts, and preregistered held-target comparisons. CPU-only."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE/'analysis'
SEEDS=(511,512)

def j(p): return json.loads(p.read_text())
def table(name, rows):
    if not rows: return
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
def delta(a,b,keys):
    return {k:a[k]-b[k] for k in keys}
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def scores(y,p,loss):
    cm=np.bincount(182*y+p,minlength=182**2).reshape(182,182)
    tp=cm.diagonal(); yt=cm.sum(1); pred=cm.sum(0)
    return dict(top1=tp.sum()/len(y),ce=loss.mean(),macro_f1=(2*tp/np.maximum(yt+pred,1)).mean(),
                macro_recall=(tp/np.maximum(yt,1)).mean())

def controls():
    import sys
    sys.path.insert(0,str(ROOT))
    from src.strategies.orderdp import OrderDPStrategy
    from types import SimpleNamespace
    rows=[]; overlaps=[]; pairs=[]
    pool=j(ROOT/'results/iwildcam_pilot/pool/pool.json')['sample_ids']
    for s in SEEDS:
        initial=[]
        for arm in ('fixed','refreshed','orderdp'):
            d=HERE/'controls'/f'seed{s}'/arm
            if not (d/'control_receipt.json').exists(): continue
            res=j(d/'result.json'); rc=j(d/'control_receipt.json')
            rng=np.random.RandomState(s+100); fixed=rng.choice(len(pool),7500,False)
            policy=OrderDPStrategy(tuple(pool),.8,.9375,s+100) if arm=='orderdp' else None
            prev=set(); seen=Counter(); initial.append(res['initialization_sha256'])
            trace=[json.loads(l) for l in (d/'batches.jsonl').read_text().splitlines()]
            assert [r['step'] for r in trace]==list(range(1,178))
            for e in range(3):
                selected=j(d/f'selection_{e+1}.json')
                epoch=[r for r in trace if r['epoch']==e+1]
                if policy: members=policy.refresh(SimpleNamespace(epoch=e)).sample_ids
                else:
                    draw=rng.choice(len(pool),7500,False) if arm=='refreshed' and e else fixed
                    members=[pool[i] for i in draw]
                order=sorted(members,key=lambda sid:hashlib.sha256(f'order:{s}:{e}:{sid}'.encode()).digest())
                assert selected==order==[sid for b in epoch for sid in b['ids']] and len(set(selected))==7500
                if policy:
                    for r in epoch: policy.observe(SimpleNamespace(sample_ids=tuple(r['ids']),losses=np.array(r['losses'],dtype='float32')))
                cur=set(selected); overlap=len(cur&prev) if e else None
                seen.update(selected); prev=cur
                overlaps.append(dict(seed=s,arm=arm,epoch=e+1,adjacent_overlap=overlap,
                    seen_total=len(seen),visits0=len(pool)-len(seen),visits1=sum(n==1 for n in seen.values()),
                    visits2=sum(n==2 for n in seen.values()),visits3=sum(n==3 for n in seen.values())))
                for split,n in [('val',14961),('id_val',7314)]:
                    with np.load(d/f'epoch_{e+1}_{split}.npz') as f:
                        y,p,ids,loss=f['targets'],f['predictions'],f['sample_ids'],f['losses']
                    assert len(set(ids))==len(y)==n and all(f':{split}:' in i for i in ids)
                    m=scores(y,p,loss); ref=res['epochs'][e][split]
                    for key,rkey in [('ce','cross_entropy'),('top1','top1_accuracy'),('macro_f1','macro_f1'),('macro_recall','macro_recall')]:
                        assert abs(m[key]-ref[rkey])<2e-6,(key,m[key],ref[rkey])
                    rows.append(dict(seed=s,arm=arm,epoch=e+1,split=split,updates=sum(r['epoch']<=e+1 for r in trace),
                                     wall_seconds=rc['control_seconds'] if e==2 else '',additional_checkpoint_seconds=rc['diagnostic_seconds'] if e==2 else '',**m))
            assert res['steps']==177 and res['samples']==22500
        assert len(set(initial))<=1
        for split in ('val','id_val'):
            latest={r['arm']:r for r in rows if r['epoch']==3 and r['seed']==s and r['split']==split}
            for a,b in [('refreshed','fixed'),('orderdp','refreshed')]:
                if a in latest and b in latest:
                    pairs.append(dict(seed=s,split=split,contrast=f'{a}-{b}',**delta(latest[a],latest[b],('ce','top1','macro_f1','macro_recall','wall_seconds'))))
    table('control_endpoints.csv',rows);table('control_contrasts.csv',pairs);table('control_membership.csv',overlaps)
    return rows,pairs,overlaps

def loso(rows,which):
    # One group per target/sequence. Fit history-only and history+age (A) or +recent sequence (B).
    folds=[];preds=[]
    groups=sorted({r['matching'] for r in rows})
    if len(groups)<3: return [],[]
    keys=['last_loss','log_age' if which!='B' else 'recent']
    for g in groups:
        tr=[r for r in rows if r['matching']!=g];te=[r for r in rows if r['matching']==g]
        w=np.array([1/sum(q['matching']==r['matching'] for q in tr) for r in tr]); w*=len(tr)/w.sum()
        y=np.array([r['omit_ce'] for r in tr]);ym=np.average(y,weights=w)
        ms=[]
        for n in (1,2):
            x=np.array([[r[k] for k in keys[:n]] for r in tr]); xx=np.array([[r[k] for k in keys[:n]] for r in te])
            mu=np.average(x,axis=0,weights=w);std=np.sqrt(np.average((x-mu)**2,axis=0,weights=w));std[std==0]=1
            x=(x-mu)/std;xx=(xx-mu)/std
            beta=np.linalg.solve(x.T@(w[:,None]*x)+np.eye(n), x.T@(w*(y-ym)))
            ms.append(ym+xx@beta)
        for r,p,q in zip(te,*ms): preds.append(dict(model=which,seed=r['seed'],step=r['step'],matching=g,context=r['context'],
             actual=r['omit_ce'],loss_pred=p,augmented_pred=q))
        yy=np.array([r['omit_ce'] for r in te]); m1,m2=[np.mean(abs(yy-a)) for a in ms]
        folds.append(dict(model=which,heldout_sequence=g,rows=len(yy),mae_loss=m1,mae_augmented=m2,delta_mae=m2-m1))
    return folds,preds

def diagnostics():
    allocation=j(HERE/'allocation.json'); val=np.array([r['label'] for r in allocation['val']])
    matches={m['name']:m for m in allocation['matches']}
    effects=[];inter=[];raw=[]; histrows=[]; modes=['ce','top1','macro_f1','macro_recall']
    stages=[]; q=[]
    for c in allocation['cells']:
        seed,t,g=c['seed'],c['step'],c['matching']
        path=HERE/'branches'; mat=matches[g]
        cell={}
        for ctx,act in c['order']:
            tag=f'{seed}_{t}_{g}_{ctx}_{act}'
            if not (path/(tag+'.json')).exists(): continue
            b=j(path/(tag+'.json'))
            assert b['horizon']==len(b['updates'])==4 and b['same_sequence']==(ctx=='similar')
            sizes=[u['batch_size'] for u in b['updates']]
            assert sizes==[128,127 if act=='omit' else 128,128,128]
            assert [u['denominator'] for u in b['updates']]==sizes
            assert b['restoration_hashes']==j(path/f'source_{seed}_{t}.json')['digests']
            with np.load(path/(tag+'.npz')) as f:
                y,p,ce=f['y'],f['pred'],f['ce']
                assert np.array_equal(y,val)
                sc=scores(y,p,ce)
            for k in modes: assert abs(sc[k]-b['scores'][k])<2e-6,(k,sc[k],b['scores'][k])
            r=dict(seed=seed,step=t,matching=g,target=mat['ids']['target'],sequence=mat['sequences']['target'],context=ctx,
                   action=act,action_seconds=b['updates'][1]['total_seconds'],model_seconds=b['updates'][1]['model_seconds'],**sc,
                   **{k:b[k] for k in ['train_seconds','eval_seconds','signal_seconds','restore_seconds','wall_seconds']})
            cell[ctx,act]=r;raw.append(r)
            if ctx=='similar' and act=='process':
                for role,h in b['histories'].items():
                    histrows.append(dict(seed=seed,step=t,matching=g,role=role,id=mat['ids'][role],**h))
        for ctx in ['similar','dissimilar']:
            if not all((ctx,a) in cell for a in ['omit','replace','process']): continue
            baseline=cell[ctx,'process']
            p=path/f'{seed}_{t}_{g}_{ctx}_process.json'
            h=j(p)['histories']['target']
            record=dict(seed=seed,step=t,matching=g,target=mat['ids']['target'],context=ctx,recent=int(ctx=='similar'),
                       last_loss=h['last_loss'],log_age=np.log1p(h['age_at_action']) if h['age_at_action'] is not None else None)
            for action in ['omit','replace']:
                record.update({action+'_'+k:v for k,v in delta(cell[ctx,action],baseline,modes+['action_seconds','model_seconds','train_seconds','wall_seconds']).items()})
            effects.append(record)
        e=[r for r in effects if (r['seed'],r['step'],r['matching'])==(seed,t,g)]
        if len(e)==2:
            assert e[0]['context']=='similar'
            inter.append(dict(seed=seed,step=t,matching=g,target=mat['ids']['target'],**delta(e[0],e[1],[a+'_'+k for a in ('omit','replace') for k in modes])))
    for s in SEEDS:
        for g in matches:
            for ctx in ('similar','dissimilar'):
                rr=sorted((r for r in effects if (r['seed'],r['matching'],r['context'])==(s,g,ctx)),key=lambda r:r['step'])
                for i,r in enumerate(rr):
                    for b in rr[:i]:
                        stages.append(dict(seed=s,matching=g,context=ctx,start=b['step'],end=r['step'],cost_start=b['omit_ce'],cost_end=r['omit_ce'],D_omit=r['omit_ce']-b['omit_ce'],D_replacement=r['replace_ce']-b['replace_ce']))
    cv=[];pred=[]
    complete=[r for r in effects if r['last_loss'] is not None and r['log_age'] is not None]
    for model in ['similar','dissimilar','B']:
        f,p=loso([r for r in complete if model=='B' or r['context']==model],model)
        cv.extend(f);pred.extend(p)
    for name,rows in [('branch_endpoints',raw),('A_costs',effects),('A_stage_changes',stages),('B_interactions',inter),('histories',histrows),('sequence_folds',cv),('heldout_sequence_predictions',pred)]:
        table(name+'.csv',rows)
    return raw,effects,inter,cv,histrows

def execute():
    OUT.mkdir(exist_ok=True)
    ctr=controls()
    br=diagnostics()
    jsonout=dict(controls=len(ctr[0])//6, complete_branches=len(br[0]), paired_omission_and_replacement=len(br[1]), complete_context_interactions=len(br[2]),
                  quality_verified_from_npz=True,control_selections_reproduced=True,
                  fixed_epoch1_vs_refreshed=[])
    for s in SEEDS:
        x=[r for r in ctr[0] if r['epoch']==1 and r['seed']==s and r['split']=='val' and r['arm'] in ('fixed','refreshed')]
        if len(x)==2:jsonout['fixed_epoch1_vs_refreshed'].append(dict(seed=s,metric_differences=delta(x[1],x[0],['ce','top1','macro_f1','macro_recall'])))
    (OUT/'audit.json').write_text(json.dumps(jsonout,indent=2)+'\n')
    print(jsonout)
if __name__=='__main__':execute()
