"""Recompute cross-target baseline and added-signal ridge MAEs from held-out archive arrays alone."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run():
    allocation=json.loads((HERE/'allocation.json').read_text())
    if not (HERE/'analysis/sequence_folds.csv').exists():
        raise RuntimeError('Outcome analysis incomplete')
    with (HERE/'analysis/sequence_folds.csv').open() as f:
        reference={(r['model'],r['heldout_sequence']):r for r in csv.DictReader(f)}
    data=[]
    for c in allocation['cells']:
        for ctx in ['similar','dissimilar']:
            tag=f"{c['seed']}_{c['step']}_{c['matching']}_{ctx}"
            with np.load(HERE/'branches'/(tag+'_omit.npz')) as a,np.load(HERE/'branches'/(tag+'_process.npz')) as b:
                dce=float(np.mean(a['ce']-b['ce']))
            hist=json.loads((HERE/'branches'/(tag+'_process.json')).read_text())['histories']['target']
            data.append((c['matching'],ctx,dce,hist['last_loss'],np.log1p(hist['age_at_action'])))
    folds=[]
    for model in ['similar','dissimilar','B']:
        out=[]
        for seq in sorted({r[0] for r in data}):
            eligible=[r for r in data if model=='B' or r[1]==model]
            train=[r for r in eligible if r[0]!=seq]
            test=[r for r in eligible if r[0]==seq]
            train_groups=Counter(r[0] for r in train)
            weights=np.array([1/train_groups[r[0]] for r in train])
            weights=weights*len(train)/weights.sum()
            ys=np.array([r[2] for r in train])
            def feats(rows, k):
                return np.array([[r[3],(r[1]=='similar') if model=='B' else r[4]] for r in rows])[:,:k]
            scores=[]
            for k in [1,2]:
                x=feats(train,k)
                mu=weights@x/weights.sum()
                std=np.sqrt(weights@((x-mu)**2)/weights.sum()); std[std==0]=1
                design=np.column_stack((np.ones(len(train)),(x-mu)/std))
                weighted=design*np.sqrt(weights)[:,None]
                penalty=np.eye(k+1)[1:,:]
                pars=np.linalg.lstsq(np.vstack((weighted,penalty)),np.r_[ys*np.sqrt(weights),np.zeros(k)],rcond=None)[0]
                estimate=np.column_stack((np.ones(len(test)),(feats(test,k)-mu)/std))@pars
                scores.append(np.mean(abs(estimate-[r[2] for r in test])))
            assert np.allclose(scores,[float(reference[model,seq][key]) for key in ('mae_loss','mae_augmented')],atol=1e-10,rtol=1e-8)
            out.append(scores)
        folds.append(dict(model=model,baseline_mae=float(np.mean(out,axis=0)[0]),augmented_mae=float(np.mean(out,axis=0)[1]),folds=len(out)))
    result=dict(verified_sequence_folds=len(reference),raw_omission_rows=len(data),grouped_mae=folds)
    (HERE/'independent_prediction_verification.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    run()
