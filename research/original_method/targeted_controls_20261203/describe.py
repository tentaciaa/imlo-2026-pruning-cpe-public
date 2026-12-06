"""Descriptive tables for the decision report. Values reconstructed by report.py."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np

HERE=Path(__file__).resolve().parent
A=HERE/'analysis'
def read(name):
    with (A/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def vals(rows,key): return np.array([float(r[key]) for r in rows])
def summary(rows,key):
    a=vals(rows,key)
    return dict(n=len(a),neg=int(sum(a<0)),pos=int(sum(a>0)),mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max()))
def outputs():
    O=read('A_costs'); B=read('B_interactions'); F=read('sequence_folds'); H=read('histories'); T=read('A_stage_changes'); raw=read('branch_endpoints')
    D={'A':{},'A_slice_metrics':{},'A_stages':{},'B':{},'cv':{},'costs':{},'histories':{},'timing':{},'BN':{},'sign_same_stage_across_seeds':{}}
    for subset in ['all','similar','dissimilar']:
        s=[r for r in O if subset=='all' or r['context']==subset]
        D['A'][subset]={k:summary(s,k) for k in ['omit_ce','replace_ce','omit_action_seconds','omit_model_seconds','omit_train_seconds','omit_wall_seconds','replace_train_seconds']}
    for k in ['omit_top1','omit_macro_f1','omit_macro_recall','replace_top1','replace_macro_f1','replace_macro_recall']:
        D['A_slice_metrics'][k]=summary(O,k)
    for a in ['omit','replace']:
        D['B'][a]=summary(B,a+'_ce')
    for k in ['omit_ce','replace_ce']:
        pair=[]
        for a in B:
            for b in B:
                if (a['seed'],b['seed'])==('511','512') and (a['matching'],a['step'])==(b['matching'],b['step']):
                    pair.append(float(a[k])*float(b[k])>0)
        D['sign_same_stage_across_seeds'][k]=[sum(pair),len(pair)]
    for s in ['511','512']:
        for c in ['similar','dissimilar']:
            D['A_stages'][s+'_'+c]=[[r['step'],float(r['omit_ce']),float(r['replace_ce'])] for r in O if (r['seed'],r['matching'],r['context'])==(s,'core',c)]
    for m in ['similar','dissimilar','B']:
        s=[r for r in F if r['model']==m]
        D['cv'][m]={k:summary(s,k) for k in ('mae_loss','mae_augmented','delta_mae')}
    D['timing']={k:sum(vals(raw,k)) for k in ('train_seconds','eval_seconds','restore_seconds','signal_seconds','wall_seconds')}
    D['costs']=json.loads((HERE/'budget.json').read_text())['seconds_at_last_transition']
    D['from_nonpositive_to_positive']=[r for r in T if float(r['cost_start'])<=0<float(r['cost_end'])]
    D['from_positive_to_nonpositive']=[r for r in T if float(r['cost_end'])<=0<float(r['cost_start'])]
    tar=[r for r in H if r['role']=='target']
    D['histories']={k:summary(tar,k) for k in ['count','last_loss','age_at_action','last_confidence']}
    D['histories']['predictions_agree_with_previous']=[sum(r['last_prediction']==r['previous_prediction'] for r in tar if r['previous_prediction']),sum(bool(r['previous_prediction']) for r in tar)]
    D['histories']['loss_changes']=[float(r['last_loss'])-float(r['prev_loss']) for r in tar if r['prev_loss']]
    for role1,role2 in [('similar','dissimilar'),('target','replacement')]:
        a=[r for r in H if r['role']==role1]; b=[r for r in H if r['role']==role2]
        assert [(r['seed'],r['step'],r['matching']) for r in a]==[(r['seed'],r['step'],r['matching']) for r in b]
        d=np.abs(vals(a,'last_loss')-vals(b,'last_loss'))
        D['histories'][f'diff_{role1}_{role2}']=dict(median=float(np.median(d)),max=float(d.max()))
    with (A/'descriptive.json').open('w') as f: json.dump(D,f,indent=2)
    return D

if __name__=='__main__': outputs()
