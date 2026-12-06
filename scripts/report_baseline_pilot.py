"""Regenerate descriptive pilot statistics and plots from recorded artifacts only.

No dataset is opened and no model is imported or executed. Sample SD uses ddof=1.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

METHODS = ('full', 'random', 'el2n')
COLORS = dict(full='#2463A0', random='#D7821D', el2n='#278363')

def read(path):
    return json.loads(path.read_text())

def summary(values):
    return dict(n=len(values), mean=statistics.mean(values) if values else None,
                sample_sd=statistics.stdev(values) if len(values)>1 else None)

def csv_write(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def analyze(root):
    config=read(root/'config.json'); runs=[]; perclass=[]
    for method in METHODS:
        for seed in config['target_seeds']:
            path=root/f'{method}_{seed}_result.json'
            if not path.exists():
                path=root/f'{method}_{seed}_partial.json'
            if not path.exists(): continue
            run=read(path); run['method']=method; runs.append(run)
            if not run.get('history'): continue
            metric=run['history'][-1]['validation']
            if metric is None: continue
            for cls,acc in enumerate(metric['per_class_accuracy']):
                cm=metric['confusion_matrix']; tp=cm[cls][cls]; support=sum(cm[cls]); pred=sum(row[cls] for row in cm)
                precision=tp/pred if pred else 0.; recall=tp/support if support else 0.
                perclass.append(dict(method=method,seed=seed,complete=run['complete'],epoch=run['history'][-1]['epoch']+1,
                    class_index=cls,support=support,correct=tp,predicted_count=pred,accuracy=acc,precision=precision,recall=recall,
                    f1=2*precision*recall/(precision+recall) if precision+recall else 0.))
    final=[]
    for run in runs:
        if not run.get('history') or run['history'][-1]['validation'] is None: continue
        metric=run['history'][-1]['validation']
        final.append(dict(method=run['method'],seed=run['seed'],complete=run['complete'],completed_epochs=run['completed_epochs'],
            **{key:metric[key] for key in ('top1_accuracy','top5_accuracy','macro_f1','cross_entropy')},
            optimizer_steps=run['optimizer_steps'],processed_training_samples=run['processed_training_samples'],target_wall_seconds=run['wall_seconds']))
    stats={method:{key:summary([r[key] for r in final if r['method']==method and r['complete']]) for key in
        ('top1_accuracy','top5_accuracy','macro_f1','cross_entropy','target_wall_seconds')} for method in METHODS}
    pairs=[]
    for method in ('random','el2n'):
        for seed in config['target_seeds']:
            selected={r['method']:r for r in final if r['seed']==seed and r['complete']}
            if 'full' not in selected or method not in selected: continue
            a,b=selected['full'],selected[method]
            pairs.append(dict(method=method,seed=seed,accuracy_degradation_pp=100*(a['top1_accuracy']-b['top1_accuracy']),
                              top1_difference_pp=100*(b['top1_accuracy']-a['top1_accuracy'])))
    return config,runs,final,perclass,stats,pairs

def verify_recorded_inputs(root, runs):
    """Cross-check recorded populations and endpoints without opening dataset bytes."""
    import math
    pool=read(root/'pool.json'); ids=pool['sample_ids']; labels=pool['labels']
    payload={k:v for k,v in pool.items() if k not in ('content_hash','training_source_sha256')}
    # Original hash sorted integer class keys numerically before JSON serialization.
    payload['class_distribution']={int(k):v for k,v in payload['class_distribution'].items()}
    assert hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()).hexdigest()==pool['content_hash']
    assert len(ids)==5000 and len(set(ids))==5000 and len(labels)==5000
    assert all(labels.count(c)==50 for c in range(100))
    selections={}
    for method in METHODS:
        selection=read(root/f'{method}_selection.json'); kept=selection['sample_ids'];selections[method]=kept
        assert len(kept)==(5000 if method=='full' else 2500) and len(set(kept))==len(kept)
        assert set(kept)<=set(ids)
        expected=[0]*100; labelmap=dict(zip(ids,labels))
        for sid in kept:expected[labelmap[sid]]+=1
        assert expected==selection['class_distribution']
    score=read(root/'scores.json'); assert len(score['sample_ids'])==len(score['scores'])==5000
    assert set(score['sample_ids'])==set(ids) and len(set(score['sample_ids']))==5000
    assert all(math.isfinite(v) and 0<=v<=math.sqrt(2)+1e-6 for v in score['scores'])
    ranked=sorted(zip(score['sample_ids'],score['scores']),key=lambda x:(-x[1],x[0]))
    assert set(selections['el2n'])=={sid for sid,_ in ranked[:2500]}
    scorer=read(root/'scorer_result.json'); assert scorer['complete'] and scorer['completed_epochs']==5
    for run in runs:
        assert run['initialization_sha256']!=scorer['initialization_sha256']
        if not run['complete']:continue
        expected=5000 if run['method']=='full' else 2500
        assert run['completed_epochs']==10 and run['optimizer_steps']==10*math.ceil(expected/64)
        assert run['processed_training_samples']==10*expected
        assert len(run['history'])==10
        for event in run['history']:
            metric=event['validation'];cm=metric['confusion_matrix']
            assert len(cm)==100 and all(len(row)==100 for row in cm)
            assert sum(map(sum,cm))==5000 and metric['sample_count']==5000
            assert all(sum(row)==50 for row in cm)
            assert math.isclose(sum(cm[i][i] for i in range(100))/5000,metric['top1_accuracy'],abs_tol=1e-12)
    for seed in {r['seed'] for r in runs}:
        assert len({r['initialization_sha256'] for r in runs if r['seed']==seed})==1
    return dict(pool_content_hash_verified=True,pool_unique_count=5000,pool_classes=100,pool_per_class=50,score_count=5000,
        el2n_top_rank_membership_verified=True,selection_counts_verified=True,complete_endpoint_confusions_verified=True,
        paired_initialization_hashes_verified=True,scorer_initialization_distinct=True)

def plots(root,out,runs,costs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    for scope in ('epoch','compute'):
        fig, axes=plt.subplots(1,1 if scope=='epoch' else 2,figsize=(8,4.6) if scope=='epoch' else (12,4.6),squeeze=False)
        for panel,ax in enumerate(axes[0]):
            reuse=1 if panel==0 else 3
            for method in METHODS:
                found=False
                for run in runs:
                    if run['method']!=method:continue
                    hist=[e for e in run.get('history',[]) if e['validation'] is not None]
                    if not hist:continue
                    x=[e['epoch']+1 if scope=='epoch' else e['cumulative_wall_seconds']+costs[method]['acquisition_seconds']/reuse for e in hist]
                    ax.plot(x,[100*e['validation']['top1_accuracy'] for e in hist],label=method if not found else None,
                            color=COLORS[method],marker={1401:'o',1402:'s',1403:'^'}.get(run['seed'],'.'),markersize=3,linewidth=1.4,alpha=.8)
                    found=True
            ax.set(xlabel='Completed target epoch' if scope=='epoch' else 'Cumulative wall time (seconds)',ylabel='Tuning-validation Top-1 accuracy (%)',
                   title='Actual paired target trajectories' if scope=='epoch' else ('Standalone acquisition' if reuse==1 else 'Acquisition amortized over 3 uses'))
            ax.grid(alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(out/f'accuracy_vs_{scope}.png');plt.close(fig)
    scorepath=root/'scores.json'
    if scorepath.exists():
        score=read(scorepath); selected=set(read(root/'el2n_selection.json')['sample_ids'])
        kept=[v for sid,v in zip(score['sample_ids'],score['scores']) if sid in selected]
        discarded=[v for sid,v in zip(score['sample_ids'],score['scores']) if sid not in selected]
        fig,ax=plt.subplots(figsize=(8,4.5));ax.hist([discarded,kept],bins=40,stacked=True,label=['Discarded','Retained'],color=['#AAB8C6',COLORS['el2n']])
        ax.set(xlabel='Unsquared EL2N score',ylabel='Pilot examples',title='One scorer, fixed epoch-5 checkpoint');ax.legend();fig.tight_layout();fig.savefig(out/'el2n_scores.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.5))
    for method in METHODS:
        p=root/f'{method}_selection.json'
        if p.exists():ax.plot(range(100),read(p)['class_distribution'],label=method,color=COLORS[method],linewidth=1.2,marker='.' if method!='full' else None)
    ax.set(xlabel='CIFAR-100 class index',ylabel='Retained examples',title='Shared static subset class counts (no pruning quotas)',ylim=(0,55));ax.legend();fig.tight_layout();fig.savefig(out/'retained_classes.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
    for ax,reuse in zip(axes,(1,3)):
        shown=[m for m in METHODS if costs[m]['mean_target_seconds'] is not None]
        bottoms=[0.]*len(shown)
        for key,label,color in [('common_seconds','Common preparation','#AF9BC5'),('scorer_seconds','Scorer training + I/O','#75579C'),('selection_scoring_seconds','Scoring / selection / I/O','#C8BADD'),('training_seconds','Target training','#2463A0'),('validation_seconds','Validation','#D7821D'),('checkpoint_seconds','Checkpoint','#278363'),('other_seconds','Initialization / I/O / other','#9CA5AD')]:
            values=[costs[m].get(key,0)/(reuse if key in ('common_seconds','scorer_seconds','selection_scoring_seconds') else 1) for m in shown]
            ax.bar(shown,values,bottom=bottoms,label=label,color=color);bottoms=[a+b for a,b in zip(bottoms,values)]
        ax.set(title='Standalone one-use' if reuse==1 else 'Three-use amortized per target',ylabel='Observed wall seconds (mean target)');ax.set_ylim(bottom=0)
    axes[1].legend(loc='upper left',bbox_to_anchor=(1.02,1));fig.tight_layout();fig.savefig(out/'cost_breakdown.png');plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results/baseline_pilot_20261127'));p.add_argument('--no-plots',action='store_true');args=p.parse_args()
    root=args.results
    config,runs,final,perclass,stats,pairs=analyze(root)
    if not runs:
        p.error('No target results exist. Smoke/calibration is not a scientific method comparison; no plots or zero-cost results generated.')
    checks=verify_recorded_inputs(root,runs)
    out=root/'analysis';out.mkdir(exist_ok=True)
    # This accounting adapter is intentionally explicit about the runner's schema.
    common=read(root/'pilot_common_cost.json')['measured_wall_seconds'] if (root/'pilot_common_cost.json').exists() else 0.
    acq_path=root/'acquisition_cost.json'
    if not acq_path.exists():
        p.error('Target comparison requires a recorded complete acquisition ledger.')
    acquisition=read(acq_path)
    if set(METHODS)-set(acquisition):
        p.error('Missing method acquisition; unknown cost cannot be replaced with zero.')
    costs={}
    for method in METHODS:
        acquisition_s=common+acquisition.get(method,{}).get('wall_seconds',0)
        completed=[r for r in runs if r['method']==method and r['complete']]
        parts=dict(training_seconds=0.,validation_seconds=0.,checkpoint_seconds=0.)
        for r in completed:
            for rec in r.get('cost',{}).get('records',[]):
                # total depth0 encompasses all; depth1 and disjoint inner training stages are handled below.
                stage=rec['stage']; depth=rec['depth']; sec=rec['wall_seconds']/len(completed)
                if stage=='validation' and depth==1:parts['validation_seconds']+=sec
                elif stage=='checkpoint' and depth==1:parts['checkpoint_seconds']+=sec
                elif stage in ('forward','backward','optimizer','data_loading','transfer') and depth==1:parts['training_seconds']+=sec
        target=statistics.mean(r['wall_seconds'] for r in completed) if completed else None
        costs[method]=dict(acquisition_seconds=acquisition_s,common_seconds=common,
             scorer_seconds=acquisition[method].get('scorer_wall_seconds',0.),
             selection_scoring_seconds=acquisition[method]['wall_seconds']-acquisition[method].get('scorer_wall_seconds',0.),
             mean_target_seconds=target,**parts,
             other_seconds=target-sum(parts.values()) if target is not None else None,
             standalone_seconds=acquisition_s+target if target is not None else None,
             amortized_three_seconds=acquisition_s/3+target if target is not None else None)
    for r in final:
        acq=costs[r['method']]['acquisition_seconds'];r.update(acquisition_seconds=acq,standalone_seconds=acq+r['target_wall_seconds'],amortized_three_seconds=acq/3+r['target_wall_seconds'])
    for pair in pairs:
        a=next(r for r in final if r['method']=='full' and r['seed']==pair['seed']);b=next(r for r in final if r['method']==pair['method'] and r['seed']==pair['seed'])
        pair.update(standalone_compute_savings=1-b['standalone_seconds']/a['standalone_seconds'],amortized_three_compute_savings=1-b['amortized_three_seconds']/a['amortized_three_seconds'])
    paired_stats={m:{k:summary([r[k] for r in pairs if r['method']==m]) for k in ('accuracy_degradation_pp','standalone_compute_savings','amortized_three_compute_savings')} for m in ('random','el2n')}
    csv_write(out/'per_seed.csv',final);csv_write(out/'per_class.csv',perclass);csv_write(out/'paired_differences.csv',pairs)
    class_stats=[]
    for method in METHODS:
        for cls in range(100):
            rows=[r for r in perclass if r['method']==method and r['class_index']==cls and r['complete']]
            if not rows:continue
            item=dict(method=method,class_index=cls,n=len(rows))
            for key in ('accuracy','precision','recall','f1'):
                stat=summary([r[key] for r in rows]);item[key+'_mean']=stat['mean'];item[key+'_sample_sd']=stat['sample_sd']
            class_stats.append(item)
    csv_write(out/'per_class_summary.csv',class_stats)
    random_vs_el2n=[]
    for seed in config['target_seeds']:
        rows={r['method']:r for r in final if r['seed']==seed and r['complete']}
        if not {'random','el2n'}<=rows.keys():continue
        a,b=rows['random'],rows['el2n']
        random_vs_el2n.append(dict(seed=seed,el2n_minus_random_top1_pp=100*(b['top1_accuracy']-a['top1_accuracy']),
            el2n_relative_standalone_savings=1-b['standalone_seconds']/a['standalone_seconds'],
            el2n_relative_amortized_savings=1-b['amortized_three_seconds']/a['amortized_three_seconds']))
    csv_write(out/'el2n_vs_random.csv',random_vs_el2n)
    curves=[]
    for run in runs:
        for event in run.get('history',[]):
            if event['validation'] is None:continue
            metric=event['validation'];acq=costs[run['method']]['acquisition_seconds']
            curves.append(dict(method=run['method'],seed=run['seed'],epoch=event['epoch']+1,optimizer_steps=event['steps'],
                **{k:metric[k] for k in ('top1_accuracy','top5_accuracy','macro_f1','cross_entropy')},
                target_cumulative_seconds=event['cumulative_wall_seconds'],standalone_cumulative_seconds=acq+event['cumulative_wall_seconds'],
                amortized_three_cumulative_seconds=acq/3+event['cumulative_wall_seconds']))
    csv_write(out/'learning_curves.csv',curves)
    retained=[];retention_stats={}
    for method in METHODS:
        counts=read(root/f'{method}_selection.json')['class_distribution']
        retention_stats[method]=dict(total=sum(counts),classes_present=sum(v>0 for v in counts),classes_absent=sum(v==0 for v in counts),
            minimum=min(counts),maximum=max(counts),median=statistics.median(counts),mean=statistics.mean(counts),sample_sd=statistics.stdev(counts))
        for c,v in enumerate(counts):retained.append(dict(method=method,class_index=c,retained_count=v))
    csv_write(out/'retained_classes.csv',retained)
    scores=read(root/'scores.json')['scores']
    score_stats=dict(minimum=min(scores),maximum=max(scores),mean=statistics.mean(scores),sample_sd=statistics.stdev(scores),
        median=statistics.median(scores),minimum_retained_score=sorted(scores,reverse=True)[2499])
    stage_rows=[]
    for run in runs:
        for rec in run.get('cost',{}).get('records',[]):
            stage_rows.append(dict(owner=run['name'],stage=rec['stage'],depth=rec['depth'],wall_seconds=rec['wall_seconds'],failed=rec['failed']))
    for method,item in acquisition.items():
        for field in ('cost','scorer_cost'):
            for rec in item.get(field,{}).get('records',[]):
                stage_rows.append(dict(owner=method+'_'+field,stage=rec['stage'],depth=rec['depth'],wall_seconds=rec['wall_seconds'],failed=rec['failed']))
    csv_write(out/'timing_records.csv',stage_rows)
    budget=read(root/'execution_budget.json')
    sessions=budget['sessions']; pilot_session=next((s for s in sessions if s['mode']=='pilot'),None)
    attributable=common+sum(a['wall_seconds'] for a in acquisition.values())+sum(r['wall_seconds'] for r in runs)
    reconciliation=dict(common_seconds=common,method_acquisition_seconds=sum(a['wall_seconds'] for a in acquisition.values()),
        target_seconds=sum(r['wall_seconds'] for r in runs),attributable_subtotal_seconds=attributable,
        pilot_supervisor_seconds=pilot_session['wall_seconds'] if pilot_session and pilot_session['status']!='running' else None,
        smoke_supervisor_seconds=sum(s['wall_seconds'] for s in sessions if s['mode']=='smoke'),
        full_experimental_seconds=sum(s['wall_seconds'] for s in sessions) if all(s['status']!='running' for s in sessions) else None)
    reconciliation['unallocated_pilot_overhead_seconds']=None if reconciliation['pilot_supervisor_seconds'] is None else reconciliation['pilot_supervisor_seconds']-attributable
    observations=[r['memory'] for r in runs]+[read(root/'scorer_result.json')['memory']]
    memory=dict(max_process_lifetime_rss_bytes=max(m['peak_process_rss_bytes'] for m in observations),
        max_observed_mps_driver_bytes=max(m['backend_driver_allocated_bytes'] for m in observations),
        max_observed_mps_current_bytes=max(m['backend_current_allocated_bytes'] for m in observations),
        scope='End-of-run snapshots across scorer and targets; process RSS lifetime high-water; device values are not peaks')
    result=dict(memory=memory,artifact_checks=checks,retention=retention_stats,scores=score_stats,metrics=stats,costs=costs,reconciliation=reconciliation,paired=paired_stats,
                el2n_vs_random={k:summary([r[k] for r in random_vs_el2n]) for k in ('el2n_minus_random_top1_pp','el2n_relative_standalone_savings','el2n_relative_amortized_savings')},completed_targets=sum(r['complete'] for r in runs),present_targets=len(runs),
                statistics='Arithmetic seed mean and sample SD (ddof=1); no inference over scorer/subset variation',
                source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.json'))})
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    if not args.no_plots:plots(root,out,runs,costs)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
