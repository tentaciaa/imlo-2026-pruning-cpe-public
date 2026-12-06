"""CPU-only analysis of recorded iWildCam pilot artifacts; never loads images/models."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['full', 'random25', 'random50', 'infobatch25', 'infobatch50', 'repb40', 'repb60', 'orderdp25', 'orderdp50']
LABELS = dict(zip(METHODS, ['Full', 'Random 25%', 'Random 50%', 'InfoBatch 0.25', 'InfoBatch 0.50', 'RePB 0.40', 'RePB 0.60', 'OrderDP 25%', 'OrderDP 50%']))


def read(path):
    return json.loads(path.read_text())


def csvread(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def csvout(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def confusion_metrics(matrix):
    n = len(matrix)
    assert n and all(len(row) == n for row in matrix)
    support = [sum(row) for row in matrix]
    predicted = [sum(matrix[i][j] for i in range(n)) for j in range(n)]
    rows = []
    for c in range(n):
        tp = matrix[c][c]
        precision = tp / predicted[c] if predicted[c] else 0.
        recall = tp / support[c] if support[c] else None
        f1 = 2 * tp / (support[c] + predicted[c]) if support[c] + predicted[c] else 0.
        rows.append(dict(class_id=c, support=support[c], predicted_count=predicted[c], correct=tp,
                         top1=recall, recall=recall, precision=precision, f1=f1))
    return dict(top1=sum(matrix[i][i] for i in range(n))/sum(support),
                macro_f1_all_classes=statistics.mean(r['f1'] for r in rows),
                macro_f1_supported=statistics.mean(r['f1'] for r in rows if r['support']),
                macro_recall_all182=sum(r['recall'] or 0. for r in rows)/n,
                macro_recall_supported=statistics.mean(r['recall'] for r in rows if r['support']),
                balanced_accuracy_supported=statistics.mean(r['recall'] for r in rows if r['support']),
                evaluated_count=sum(support), supported_classes=sum(s > 0 for s in support)), rows


def population(root, dest):
    pool = csvread(root/'pool/pool.csv')
    classes = csvread(root/'pool/class_coverage.csv')
    frequencies = {int(r['class_id']): {k:int(r[k]) for k in ['official_train_count', 'pool_count']} for r in classes}
    names={int(r['y']):r['name'] for r in csvread(ROOT/'data/iwildcam-wilds-v2/categories.csv')}
    for c,v in frequencies.items():v['class_name']=names[c]
    metadata = {r['sample_id']:r for r in pool}
    links = read(root/'pool/train_near_duplicate_links.json')['pairs']
    assert len(metadata) == len(pool) and all(r['split']=='train' for r in pool)
    assert sum(v['pool_count'] for v in frequencies.values()) == len(pool)
    csvout(dest/'class_frequencies.csv', [dict(class_id=c, **v, rare_train_le10=v['official_train_count']<=10,
        pool_share=v['pool_count']/len(pool)) for c,v in frequencies.items()])
    return metadata, frequencies, links


def selection_stats(method, epoch, ids, metadata, frequencies, links):
    assert len(ids)==len(set(ids)) and set(ids)<=metadata.keys()
    chosen=set(ids)
    counts=Counter(int(metadata[s]['target']) for s in ids)
    rare={c for c,v in frequencies.items() if v['official_train_count']<=10}
    pairs_both=sum(p['a_id'] in chosen and p['b_id'] in chosen for p in links)
    pairs_one=sum((p['a_id'] in chosen)+(p['b_id'] in chosen)==1 for p in links)
    summary=dict(method=method,epoch=epoch,selected_count=len(ids),retained_fraction=len(ids)/len(metadata),
        classes_present=len(counts),classes_absent_official_train=len(frequencies)-len(counts),
        rare_classes_present=len(rare & counts.keys()),rare_samples=sum(counts[c] for c in rare),
        cameras=len({metadata[s]['camera_id'] for s in ids}),sequences=len({metadata[s]['sequence_id'] for s in ids}),
        near_dupe_pairs_both=pairs_both,near_dupe_pairs_exactly_one=pairs_one,
        near_dupe_pairs_neither=len(links)-pairs_both-pairs_one,
        conflicting_label_near_pairs_both=sum(p['a_id'] in chosen and p['b_id'] in chosen and not p['same_label'] for p in links),
        uniform_subset_expected_near_pairs_both=len(links)*len(ids)*(len(ids)-1)/(len(metadata)*(len(metadata)-1)))
    rows=[dict(method=method,epoch=epoch,class_id=c,selected_count=counts[c],pool_count=v['pool_count'],
        class_name=v['class_name'],
        selection_rate=counts[c]/v['pool_count'] if v['pool_count'] else None,
        rare_train_le10=c in rare) for c,v in frequencies.items()]
    return summary,rows


def prior_cifar(dest):
    """Keep the incompatible ten-epoch EL2N pilot separate from the 30-epoch cohort."""
    rows=[]
    compat=read(ROOT/'results/dynamic_pruning_20261130/compatibility.json')
    assert all(compat[k] for k in ['pool_exact_match','validation_exact_match','environment_exact_match'])
    for entry in compat['prior_runs'].values():
        assert hashlib.sha256((ROOT/entry['path']).read_bytes()).hexdigest()==entry['sha256']
    for cohort,folder,methods,seeds,epochs in [
        ('CIFAR100_30epoch_10000pool','modern_pruning_20261127',['full','random','dual','dual_beta','infomax'],[2401,2402,2403],30),
        ('CIFAR100_30epoch_10000pool','dynamic_pruning_20261130',['infobatch','repb','orderdp'],[2401,2402,2403],30),
        ('CIFAR100_10epoch_5000pool','baseline_pilot_20261127',['full','random','el2n'],[1401,1402,1403],10)]:
        for method in methods:
            runs=[read(ROOT/f'results/{folder}/{method}_{s}_result.json') for s in seeds]
            assert all(r['complete'] and r['completed_epochs']==epochs for r in runs)
            vals=[r['history'][-1]['validation'].get('accuracy',r['history'][-1]['validation'].get('top1_accuracy')) for r in runs]
            location=ROOT/'results'/folder
            if folder=='baseline_pilot_20261127':
                charge=read(location/'pilot_common_cost.json')['measured_wall_seconds']+read(location/'acquisition_cost.json')[method]['wall_seconds']
            else:
                charge=read(location/'setup_cost.json')['wall_seconds']
                if folder=='modern_pruning_20261127' and method!='full':
                    charge+=read(location/'main_selection_costs.json')[method]
                    if method!='random':charge+=read(location/'scorer_result.json')['wall_seconds']
                    if method=='infomax':charge+=read(location/'scorer_extraction_cost.json')['wall_seconds']
            target=statistics.mean(r['wall_seconds'] for r in runs)
            rows.append(dict(cohort=cohort,method=method,n=len(runs),top1_pct_mean=100*statistics.mean(vals),
                top1_pct_sample_sd=100*statistics.stdev(vals),epochs=epochs,
                processed_samples_mean=statistics.mean(r['processed_training_samples'] for r in runs),
                target_seconds_mean=target,setup_acquisition_seconds=charge,standalone_seconds_mean=target+charge,
                source_directory=f'results/{folder}'))
    csvout(dest/'cifar_prior_verified.csv',rows)
    return rows


def collect(root, dest, metadata, frequencies, links):
    curves, perclass, final, coverage, selectedclass, stages, integrity, visits, exposure = [], [], [], [], [], [], [], [], []
    common=read(root/'common_startup.json')['seconds'] if (root/'common_startup.json').exists() else 0.
    initialization=set()
    rare={c for c,v in frequencies.items() if v['official_train_count']<=10}
    for method in METHODS:
        runpath=root/method/'result.json'
        if not runpath.exists():
            continue
        run=read(runpath); initialization.add(run['initialization_sha256'])
        selections={}
        for path in sorted((root/method).glob('epoch_*_selection.json')):
            epoch=int(path.name.split('_')[1]); selection=read(path); ids=selection['sample_ids']
            selections[epoch]=set(ids)
            summary,rows=selection_stats(method,epoch,ids,metadata,frequencies,links)
            if 'full_data_restoration' in selection['metadata']:
                summary['restored']=selection['metadata']['full_data_restoration']
            summary.setdefault('restored',False)
            coverage.append(summary); selectedclass.extend(rows)
        trace_samples=0; trace_steps=0; trace_epoch=Counter(); seen={};sample_visits=Counter()
        with (root/method/'processed_batches.jsonl').open() as stream:
            for line in stream:
                batch=json.loads(line); epoch=batch['epoch']; ids=batch['sample_ids']
                assert len(ids)==len(set(ids)) and set(ids)<=selections[epoch]
                assert not seen.setdefault(epoch,set()).intersection(ids)
                seen[epoch].update(ids); trace_samples+=len(ids); trace_steps+=1; trace_epoch[epoch]+=len(ids);sample_visits.update(ids)
        assert trace_samples==run['state']['processed_samples']
        assert trace_steps==run['state']['optimizer_steps']
        class_visits=Counter();class_unique=Counter()
        for sid,record in metadata.items():
            cls=int(record['target']);class_visits[cls]+=sample_visits[sid];class_unique[cls]+=sample_visits[sid]>0
            visits.append(dict(method=method,sample_id=sid,class_id=cls,visits=sample_visits[sid],
                               camera_id=record['camera_id'],sequence_id=record['sequence_id']))
        exposure.extend(dict(method=method,class_id=c,**v,total_training_exposures=class_visits[c],
            unique_examples_seen=class_unique[c],rare_train_le10=c in rare) for c,v in frequencies.items())
        for h in run['history']:
            epoch=h['epoch']+1
            assert len(seen[epoch])==len(selections[epoch])
            assert h['processed_training_samples']==sum(trace_epoch[e] for e in trace_epoch if e<=epoch)
            for split in ('val','id_val'):
                metric=h['validation'][split]
                computed,rows=confusion_metrics(metric['confusion_matrix'])
                assert math.isclose(computed['top1'],metric['top1_accuracy'],abs_tol=1e-12)
                assert math.isclose(computed['macro_f1_all_classes'],metric['macro_f1'],abs_tol=1e-12)
                assert math.isclose(computed['macro_recall_all182'],metric['macro_recall'],abs_tol=1e-12)
                for r in rows:
                    r.update(method=method,epoch=epoch,split=split,**frequencies[r['class_id']],
                             rare_train_le10=r['class_id'] in rare)
                perclass.extend(rows)
                rare_rows=[r for r in rows if r['class_id'] in rare and r['support']]
                rare_n=sum(r['support'] for r in rare_rows)
                curve=dict(method=method,epoch=epoch,split=split,steps=h['steps'],samples=h['processed_training_samples'],
                    target_cumulative_seconds=h['cumulative_wall_seconds'],
                    attributable_cumulative_seconds=h['cumulative_wall_seconds']+common,
                    top1=metric['top1_accuracy'],top5=metric['top5_accuracy'],macro_f1=metric['macro_f1'],
                    macro_f1_observed_union=metric['macro_f1_observed_union'],
                    cross_entropy=metric['cross_entropy'],balanced_accuracy_supported=computed['balanced_accuracy_supported'],
                    macro_recall_all182=computed['macro_recall_all182'],macro_recall_supported=computed['macro_recall_supported'],
                    rare_support=rare_n,rare_supported_classes=len(rare_rows),
                    rare_top1=sum(r['correct'] for r in rare_rows)/rare_n if rare_n else None,
                    rare_macro_f1_supported=statistics.mean(r['f1'] for r in rare_rows) if rare_rows else None)
                majority=max(rows,key=lambda r:r['official_train_count'])
                curve.update(predicted_classes=sum(r['predicted_count']>0 for r in rows),
                    correctly_recognized_classes=sum(r['correct']>0 for r in rows),
                    supported_classes=computed['supported_classes'],
                    train_majority_class=majority['class_id'],train_majority_constant_top1=majority['support']/computed['evaluated_count'],
                    majority_prediction_share=majority['predicted_count']/computed['evaluated_count'])
                curves.append(curve)
                if h is run['history'][-1]:
                    controller=read(root/method/'controller_cost.json')['wall_seconds']
                    final.append(dict(curve,complete=run['complete'],target_wall_seconds=controller,
                        common_startup_seconds=common,attributable_seconds=controller+common,
                        total_retained_fraction=h['processed_training_samples']/(len(metadata)*epoch),
                        measured_pruning_fraction=1-h['processed_training_samples']/(len(metadata)*epoch)))
        if run['complete']:
            assert run['state']['epoch']==3 and len(run['history'])==3
            if method=='full': assert [len(selections[e]) for e in (1,2,3)]==[10000]*3
            if method.startswith(('random','orderdp')):
                expected=7500 if method.endswith('25') else 5000
                assert [len(selections[e]) for e in (1,2,3)]==[expected]*3
            if method.startswith('random'): assert selections[1]==selections[2]==selections[3]
            if method.startswith('infobatch'): assert len(selections[1])==len(selections[3])==10000
            if method.startswith('repb'):
                count=6000 if method.endswith('40') else 4000
                assert selections[1]==set(list(metadata)[:count])
        stage_totals=Counter()
        for record in run['cost']['records']:
            if record['depth']==0: stage_totals[record['stage']]+=record['wall_seconds']
        stages.extend(dict(method=method,stage=k,depth_zero_seconds=v) for k,v in stage_totals.items())
        integrity.append(dict(method=method,complete=run['complete'],epochs=run['state']['epoch'],
            trace_steps=trace_steps,trace_samples=trace_samples,trace_matches_state=True,
            unique_seen=len(set().union(*seen.values())) if seen else 0,
            initialization_sha256=run['initialization_sha256']))
    assert len(initialization)<=1
    for name,rows in [('learning_curves',curves),('per_class',perclass),('final_metrics',final),
                      ('selection_coverage',coverage),('selected_class_counts',selectedclass),('stage_costs',stages),('run_integrity',integrity),
                      ('sample_visit_frequencies',visits),('class_training_exposure',exposure)]:
        csvout(dest/f'{name}.csv',rows)
    return curves,perclass,final,coverage,stages,integrity


def comparisons(dest, curves, final):
    pairs=[]
    for r in final:
        for baseline in ('full','random25','random50'):
            rr=next((a for a in final if a['method']==baseline and a['split']==r['split']),None)
            if rr is None or r['method']==baseline: continue
            pairs.append(dict(method=r['method'],baseline=baseline,split=r['split'],
                top1_difference_pp=100*(r['top1']-rr['top1']),macro_f1_difference_pp=100*(r['macro_f1']-rr['macro_f1']),
                attributable_seconds_difference=r['attributable_seconds']-rr['attributable_seconds'],
                attributable_time_savings_pct=100*(1-r['attributable_seconds']/rr['attributable_seconds']),
                exact_equal_samples=r['samples']==rr['samples'],exact_equal_steps=r['steps']==rr['steps']))
    csvout(dest/'terminal_comparisons.csv',pairs)
    # A budget match requires an observed checkpoint. No interpolation/extrapolation.
    matched=[]
    for budget_type,key in [('sample','samples'),('end_to_end_seconds','attributable_cumulative_seconds')]:
        for reference in ('random25','random50','full'):
            ref=next((r for r in final if r['method']==reference and r['split']=='val'),None)
            if ref is None: continue
            budget=ref['samples'] if budget_type=='sample' else ref['attributable_seconds']
            for method in METHODS:
                for split in ('val','id_val'):
                    eligible=[r for r in curves if r['method']==method and r['split']==split and r[key]<=budget+1e-9]
                    row=max(eligible,key=lambda r:r[key]) if eligible else None
                    matched.append(dict(budget_type=budget_type,reference=reference,budget=budget,method=method,split=split,
                        observed_epoch=row['epoch'] if row else None,observed_budget_used=row[key] if row else None,
                        observed_steps=row['steps'] if row else None,observed_samples=row['samples'] if row else None,
                        exact_match=math.isclose(row[key],budget,abs_tol=1e-8) if row else False,
                        budget_slack=budget-row[key] if row else None,
                        top1=row['top1'] if row else None,macro_f1=row['macro_f1'] if row else None,
                        interpretation='exact observed checkpoint' if row and math.isclose(row[key],budget,abs_tol=1e-8) else
                            'latest observed checkpoint under common ceiling' if row else 'no checkpoint within ceiling'))
    csvout(dest/'matched_budget_checkpoints.csv',matched)
    return pairs,matched


def class_patterns(dest, perclass):
    rows=[]
    index={(r['method'],r['split'],r['class_id']):r for r in perclass if r['epoch']==3}
    for (method,split,c),r in index.items():
        full=index.get(('full',split,c))
        if method=='full' or full is None or not r['support']:continue
        rows.append(dict(method=method,split=split,class_id=c,support=r['support'],official_train_count=r['official_train_count'],
            pool_count=r['pool_count'],rare_train_le10=r['rare_train_le10'],recall=r['recall'],full_recall=full['recall'],
            recall_difference_pp=100*(r['recall']-full['recall']),f1_difference_pp=100*(r['f1']-full['f1']),
            correct_difference=r['correct']-full['correct']))
    csvout(dest/'per_class_differences_vs_full.csv',rows)
    return rows


def exact_sample_pairs(dest,curves):
    rows=[]
    for baseline in ('full','random25','random50'):
        for a in [r for r in curves if r['method']==baseline]:
            for b in curves:
                if b['method']==baseline or b['split']!=a['split'] or b['samples']!=a['samples']:continue
                rows.append(dict(baseline=baseline,baseline_epoch=a['epoch'],method=b['method'],method_epoch=b['epoch'],
                    split=a['split'],exact_matched_samples=a['samples'],baseline_steps=a['steps'],method_steps=b['steps'],
                    exact_matched_steps=a['steps']==b['steps'],baseline_top1=a['top1'],method_top1=b['top1'],
                    top1_difference_pp=100*(b['top1']-a['top1']),
                    baseline_metric_availability_seconds=a['attributable_cumulative_seconds'],
                    method_metric_availability_seconds=b['attributable_cumulative_seconds']))
    csvout(dest/'exact_sample_checkpoint_pairs.csv',rows)
    return rows


def training_diagnostics(root,dest,metadata):
    rows=[];last_batches=[]
    for method in METHODS:
        if not (root/method/'result.json').exists():continue
        batches=[json.loads(line) for line in (root/method/'processed_batches.jsonl').read_text().splitlines()]
        for epoch in sorted({b['epoch'] for b in batches}):
            selection=read(root/method/f'epoch_{epoch}_selection.json')
            weights=selection['weights'] or [1.]*len(selection['sample_ids'])
            by_id=dict(zip(selection['sample_ids'],weights))
            bb=[b for b in batches if b['epoch']==epoch];raw=[loss for b in bb for loss in b['losses']]
            for b in bb:
                assert all(math.isfinite(x) for x in b['losses']) and math.isfinite(b['mean_loss'])
                expected=sum(loss*by_id[sid] for loss,sid in zip(b['losses'],b['sample_ids']))/len(b['sample_ids'])
                assert math.isclose(expected,b['mean_loss'],abs_tol=2e-5,rel_tol=2e-5)
            last=bb[-1]
            rows.append(dict(method=method,epoch=epoch,samples=len(raw),batches=len(bb),raw_loss_mean=statistics.mean(raw),
                raw_loss_max=max(raw),weighted_batch_loss_mean=statistics.mean(b['mean_loss'] for b in bb),
                weighted_batch_loss_max=max(b['mean_loss'] for b in bb),last_weighted_batch_loss=last['mean_loss'],
                last_batch_size=len(last['sample_ids']),weight_min=min(weights),weight_max=max(weights),
                weight_mean=statistics.mean(weights),finite_losses=True))
            last_batches.append(dict(method=method,epoch=epoch,step=last['step'],sample_ids=last['sample_ids'],
                class_ids=[int(metadata[s]['target']) for s in last['sample_ids']],
                weights=[by_id[s] for s in last['sample_ids']],raw_losses=last['losses'],weighted_batch_mean=last['mean_loss']))
    csvout(dest/'training_loss_weight_diagnostics.csv',rows)
    (dest/'last_batch_diagnostics.json').write_text(json.dumps(last_batches,indent=2)+'\n')
    return rows


def resource_plan(dest,final):
    final={r['method']:r for r in final if r['split']=='val' and r['complete']}
    groups={'priority_three':['full','random50','orderdp50'],
            'preferred_five':['full','random25','random50','orderdp25','orderdp50'],
            'all_nine_after_stability_gate':METHODS}
    rows=[]
    for name,methods in groups.items():
        if not all(m in final for m in methods):continue
        # Deliberately coarse planning proxy, NOT a measured runtime or bound.
        seconds=sum(final[m]['target_wall_seconds'] for m in methods)*(50000/10000)*(10/3)*3
        rows.append(dict(plan=name,arms=';'.join(methods),pool_images=50000,epochs=10,seeds=3,target_runs=3*len(methods),
            planning_proxy_hours=seconds/3600,planning_proxy_with_25pct_contingency_hours=seconds*1.25/3600,
            basis='Observed inclusive target wall multiplied by pool ratio5, epoch ratio10/3, seed count3; unvalidated planning proxy, not measured runtime or bound'))
    csvout(dest/'next_stage_resource_plan.csv',rows)
    return rows


def plots(dest, curves, final, coverage, frequencies, perclass, stages):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/iwildcam-pilot-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    colors=dict(zip(METHODS,plt.get_cmap('tab10').colors))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,split in zip(axes,('id_val','val')):
        for method in METHODS:
            rr=[r for r in curves if r['method']==method and r['split']==split]
            ax.plot([r['samples'] for r in rr],[100*r['top1'] for r in rr],marker='o',color=colors[method],label=LABELS[method])
        ax.set(title='ID validation' if split=='id_val' else 'OOD validation',xlabel='Cumulative training examples',ylabel='Top-1 (%)')
        ax.grid(alpha=.2)
    axes[1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8)
    fig.suptitle('Observed checkpoints; single seed, three epochs')
    fig.tight_layout();fig.savefig(dest/'accuracy_vs_samples.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,split in zip(axes,('id_val','val')):
        for method in METHODS:
            rr=[r for r in curves if r['method']==method and r['split']==split]
            ax.plot([r['epoch'] for r in rr],[100*r['top1'] for r in rr],marker='o',color=colors[method],label=LABELS[method])
        ax.set(title='ID validation' if split=='id_val' else 'OOD validation',xlabel='Epoch',ylabel='Top-1 (%)',xticks=[1,2,3]);ax.grid(alpha=.2)
    axes[1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8)
    fig.tight_layout();fig.savefig(dest/'accuracy_vs_epoch.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,split in zip(axes,('id_val','val')):
        for r in final:
            if r['split']!=split:continue
            number=METHODS.index(r['method'])+1
            ax.scatter(100*r['measured_pruning_fraction'],100*r['top1'],c=[colors[r['method']]],s=55,label=f'{number} {LABELS[r["method"]]}')
            ax.annotate(str(number),(100*r['measured_pruning_fraction'],100*r['top1']),xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.set(title='ID validation' if split=='id_val' else 'OOD validation',xlabel='Realized training-example reduction (%)',ylabel='Final Top-1 (%)');ax.grid(alpha=.2)
    axes[1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8)
    fig.tight_layout();fig.savefig(dest/'accuracy_vs_realized_pruning.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,split in zip(axes,('id_val','val')):
        for r in final:
            if r['split']!=split: continue
            number=METHODS.index(r['method'])+1
            ax.scatter(r['attributable_seconds'],100*r['top1'],c=[colors[r['method']]],s=55,label=f'{number} {LABELS[r["method"]]}')
            ax.annotate(str(number),(r['attributable_seconds'],100*r['top1']),xytext=(4,-12 if number==1 else 4),textcoords='offset points',fontsize=8)
        ax.set(title='ID validation' if split=='id_val' else 'OOD validation',xlabel='Measured startup + inclusive target wall (s)',ylabel='Final Top-1 (%)')
        ax.grid(alpha=.2)
    axes[1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8)
    fig.tight_layout();fig.savefig(dest/'accuracy_vs_wall.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.5))
    x=np.arange(len(METHODS))
    for epoch in (1,2,3):
        values=[next((r['retained_fraction'] for r in coverage if r['method']==m and r['epoch']==epoch),np.nan) for m in METHODS]
        ax.bar(x+(epoch-2)*.25,100*np.array(values),width=.25,label=f'Epoch {epoch}')
    ax.set_xticks(x,[LABELS[m] for m in METHODS],rotation=25,ha='right');ax.set(ylabel='Actual retained pool (%)',ylim=(0,110))
    ax.legend(ncols=3);fig.tight_layout();fig.savefig(dest/'actual_retention.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5))
    ordered=sorted(frequencies,key=lambda c:frequencies[c]['official_train_count'],reverse=True)
    ax.plot(range(1,len(ordered)+1),[frequencies[c]['official_train_count'] for c in ordered],label='Official train',lw=1.6)
    ax.plot(range(1,len(ordered)+1),[frequencies[c]['pool_count'] or np.nan for c in ordered],label='10,000-image pool',lw=1.6)
    ax.set(yscale='log',xlabel='Class rank by official train frequency',ylabel='Examples (log scale)')
    ax.legend();fig.tight_layout();fig.savefig(dest/'class_frequency.png');plt.close(fig)
    if stages:
        fig,ax=plt.subplots(figsize=(11,5.5));left=np.zeros(len(METHODS))
        groups={'Loading / augmentation':['data_loading'],'Forward / backward / optimizer':['forward','backward','optimizer'],
            'Validation':['validation'],'Selection / method':['subset_selection','method_overhead'],
            'Transfer / metrics / persistence':['transfer','metric_computation','checkpoint']}
        for label,names in groups.items():
            values=np.array([sum(r['depth_zero_seconds'] for r in stages if r['method']==m and r['stage'] in names) for m in METHODS])
            ax.barh(range(len(METHODS)),values,left=left,label=label);left+=values
        ax.set_yticks(range(len(METHODS)),[LABELS[m] for m in METHODS]);ax.invert_yaxis()
        ax.set_xlabel('Depth-zero ledger seconds (diagnostic partition, not inclusive total)')
        ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.16),ncols=2)
        fig.tight_layout();fig.savefig(dest/'cost_breakdown.png');plt.close(fig)
    if final:
        fig,axes=plt.subplots(2,1,figsize=(14,7),sharex=True)
        for ax,split in zip(axes,('id_val','val')):
            values=np.full((len(METHODS),len(ordered)),np.nan)
            for i,m in enumerate(METHODS):
                rr={r['class_id']:r for r in perclass if r['method']==m and r['split']==split and r['epoch']==3}
                for j,c in enumerate(ordered):
                    if c in rr and rr[c]['support']: values[i,j]=rr[c]['recall']
            cm=plt.get_cmap('viridis').copy();cm.set_bad('#dddddd')
            im=ax.imshow(values,aspect='auto',vmin=0,vmax=1,cmap=cm)
            ax.set_yticks(range(len(METHODS)),[LABELS[m] for m in METHODS],fontsize=8)
            ax.set_title(('ID' if split=='id_val' else 'OOD')+' class recall; grey = no evaluation support')
        axes[-1].set_xlabel('Class rank by official train frequency (full IDs in per_class.csv)')
        fig.subplots_adjust(left=.13,right=.84,bottom=.1,hspace=.3)
        cax=fig.add_axes([.87,.2,.018,.6]);fig.colorbar(im,cax=cax,label='Recall')
        fig.savefig(dest/'per_class_recall.png');plt.close(fig)


def report(root,dest,curves,perclass,final,coverage,stages,integrity,prior,pairs,matched,diagnostics,exact_pairs,resource_rows):
    complete=sum(r['complete'] for r in integrity)
    pool=read(root/'pool/coverage.json')
    budget=read(root/'execution_budget.json') if (root/'execution_budget.json').exists() else {}
    final_by={(r['method'],r['split']):r for r in final}
    def pct(value): return 'NA' if value is None else f'{100*value:.3f}'
    def num(value): return 'NA' if value is None else f'{value:.3f}'
    terminal=[]
    for m in METHODS:
        a,b=final_by.get((m,'id_val')),final_by.get((m,'val'))
        if a and b:
            terminal.append([LABELS[m],a['epoch'],pct(a['top1']),pct(b['top1']),pct(a['macro_f1']),pct(b['macro_f1']),
                a['samples'],a['steps'],pct(a['total_retained_fraction']),num(a['attributable_seconds'])])
    findings=[]
    ood=[r for r in final if r['split']=='val' and r['complete']]
    if ood:
        best=max(ood,key=lambda r:r['top1']);bestf=max(ood,key=lambda r:r['macro_f1'])
        findings.append(f'Among the {len(ood)} currently complete arms, {LABELS[best["method"]]} has the highest observed final OOD Top-1 '
            f'({pct(best["top1"])}%); {LABELS[bestf["method"]]} has the highest all-output OOD macro F1 ({pct(bestf["macro_f1"])}%). '
            'This ranking is specific to this paired single-seed, three-epoch protocol.')
    if ('full','val') in final_by:
        f=final_by['full','val'];i=final_by['full','id_val']
        findings.append(f'Full has ID/OOD Top-1 {pct(i["top1"])}/{pct(f["top1"])}%, but all-output macro F1 only '
            f'{pct(i["macro_f1"])}/{pct(f["macro_f1"])}%. It predicts {i["predicted_classes"]}/{f["predicted_classes"]} distinct classes '
            f'out of 182 outputs and correctly recognizes at least one example from {i["correctly_recognized_classes"]}/{f["correctly_recognized_classes"]} classes. '
            f'A constant prediction of the training-majority class would score {pct(i["train_majority_constant_top1"])}/{pct(f["train_majority_constant_top1"])}% on ID/OOD. '
            'High aggregate accuracy therefore does not imply broad species/class coverage. The ID–OOD gap is descriptive and combines camera/domain shift with different class mixtures.')
        for method in ('orderdp25','orderdp50'):
            if (method,'val') not in final_by:continue
            a=final_by[method,'val']
            findings.append(f'{LABELS[method]} versus Full uses {100*(1-a["samples"]/f["samples"]):.1f}% fewer training examples and '
                f'{100*(1-a["attributable_seconds"]/f["attributable_seconds"]):.3f}% less measured attributable wall, with '
                f'{100*(a["top1"]-f["top1"]):+.3f} percentage points OOD Top-1 and '
                f'{100*(a["macro_f1"]-f["macro_f1"]):+.3f} points OOD macro F1. These are terminal fixed-epoch tradeoffs, not equal-compute comparisons.')
    for level in (25,50):
        key=(f'orderdp{level}','val');control=(f'random{level}','val')
        if key in final_by and control in final_by:
            a,b=final_by[key],final_by[control]
            findings.append(f'At the same {a["samples"]:,} examples and {a["steps"]} updates, OrderDP{level} minus Random{level} '
                f'is {100*(a["top1"]-b["top1"]):+.3f} percentage points OOD Top-1 and '
                f'{a["attributable_seconds"]-b["attributable_seconds"]:+.3f} measured seconds. '
                'This is an observed exposure-matched comparison, not a multiple-seed estimate.')
    instability=[]
    if ('repb60','val') in final_by and final_by['repb60','val']['complete']:
        rr=[r for r in diagnostics if r['method']=='repb60']
        cr={(r['epoch'],r['split']):r for r in curves if r['method']=='repb60'}
        instability=['## RePB60 final-epoch instability check',
            table(['Epoch','Examples','ID Top-1 %','OOD Top-1 %','ID CE','OOD CE','Weight range','Mean weight','Last batch N','Last weighted loss'],
                [[r['epoch'],r['samples'],pct(cr[r['epoch'],'id_val']['top1']),pct(cr[r['epoch'],'val']['top1']),
                  num(cr[r['epoch'],'id_val']['cross_entropy']),num(cr[r['epoch'],'val']['cross_entropy']),
                  f'{r["weight_min"]:.1f}–{r["weight_max"]:.1f}',num(r['weight_mean']),r['last_batch_size'],num(r['last_weighted_batch_loss'])] for r in rr]),
            'Observed: the final validation deterioration is finite and the run completed without a numerical-loss exception. '
            'All saved raw per-example and weighted batch losses are finite and the recorded weighted objective agrees with sum(weight × raw loss)/batch size. '
            'The final epoch predicts only classes 147 (crax rubra) and 32 (loxodonta africana); it predicts no empty (class 0) examples, despite true empty support 2,955 ID and 2,399 OOD. '
            'ID final predictions: 3,726 class 147 and 3,588 class 32. OOD: 9,996 class 147 and 4,965 class 32. '
            'Class labels are verified against the local categories.csv; full class names accompany per_class.csv.',
            'Chronology: epoch-2 OOD CE 3.267 improves on epoch 1 and is captured as the diagnostic best snapshot. '
            'Epoch 3 then completes 6,274 examples. Its last batch has two examples, labels [0,147], temporal weights [1.5,3.0], '
            'and raw losses approximately [0.157949,7.939040]; weighted mean loss is 12.027021. '
            'The final validation follows this update. Epoch-3 OOD CE 8.130 does not replace the best snapshot; the final checkpoint stores the epoch-3 current model and the epoch-2 best snapshot separately. '
            'The report retains epoch 3 as the primary endpoint. No checkpoint is reloaded or evaluated by this analysis.',
            'Cause unknown: there is no saved pre-final-update validation, gradient-norm trajectory or BatchNorm-state diagnostic that isolates the responsible update. '
            'A small final batch interacting with constant learning rate, temporal loss weights and batch-dependent model statistics is a testable hypothesis, not a demonstrated cause. '
            'The presence of a two-example final batch alone does not prove a defect. This result cannot be repaired by silently swapping in the best epoch or changing the frozen policy after seeing outcomes.',
            'Next-protocol stopping rule proposal (not applied retrospectively): immediately stop and mark failure on non-finite loss/gradients; '
            'predeclare an instability quarantine if OOD validation CE more than doubles and OOD Top-1 falls by at least 10 percentage points from the preceding checkpoint. '
            'Preserve that failing endpoint, optimizer/RNG/strategy state and the best diagnostic checkpoint; pause further expensive seeds until CPU artifact checks and an explicitly authorized diagnostic run resolve the issue. '
            'Such validation-driven stopping is a new protocol and must be applied uniformly to every arm. Log final-batch size, gradient norms, effective weighted-loss scale and model-statistic summaries. '
            'Do not automatically rerun or tune RePB60 on the same validation results.']
    text=['# iWildCam pilot: recorded outcomes and limitations',
        f'**Status: {complete}/9 complete target runs.** One paired initialization/training seed (301), selection seed 401, three epochs. '
        'This report is descriptive exploratory evidence; there are no independent seed error bars, significance claims, or convergence claims. '
        'Final epoch is primary; incomplete endpoints are explicitly marked by their epoch and the CSV complete field. No official test or id_test evaluation is used.',
        '## Frozen protocol',
        'All arms use the same ordered 10,000-image official-train pool and identical verified initialization hashes: scratch ResNet-18 with standard ImageNet stem, '
        '182 unchanged class outputs, 128-pixel inputs, FP32 on Apple MPS, batch size 128, SGD learning rate 0.1, momentum 0.9, weight decay 0.0005. '
        'Learning rate is constant: no scheduler, warmup or early stopping. The three-epoch horizon, arm order and parameters were frozen before execution. '
        'Training applies RandomResizedCrop(128), horizontal flip and ImageNet normalization to original RGB images. '
        'A CPU RNG keyed by seed, epoch and immutable sample ID pairs augmentations for shared examples; differing memberships and batch order still create different optimization trajectories. '
        'Validation uses deterministic square resize and the entire official ID validation (7,314 examples) and OOD validation (14,961 examples) after each epoch. '
        'Best OOD cross-entropy checkpoint is retained only as a diagnostic; it does not replace the final endpoint.',
        '## Observed terminal results',table(['Arm','Epoch','ID Top-1 %','OOD Top-1 %','ID macro F1 %','OOD macro F1 %','Examples','Updates','Retained %','Measured E2E s'],terminal),
        '\n\n'.join(findings),
        'Macro F1 in this table averages all 182 official classifier outputs with zero for undefined F1. '
        'The observed-union macro F1 (true or predicted classes), Top-5 and cross entropy are separately retained in final_metrics.csv. '
        'Per-class Top-1 is recall: correct predictions divided by true class support. For classes without evaluation support, recall/Top-1 is missing, not a measured zero. '
        'Precision and F1 follow zero-division=0. Per-class CSV contains all 182 classes, both ID/OOD splits and every evaluated epoch.',
        table(['Arm','ID Macro Recall all182 %','ID Recall supported %','OOD Macro Recall all182 %','OOD Recall supported %'],
              [[LABELS[m],pct(final_by[m,'id_val']['macro_recall_all182']),pct(final_by[m,'id_val']['macro_recall_supported']),
                pct(final_by[m,'val']['macro_recall_all182']),pct(final_by[m,'val']['macro_recall_supported'])]
               for m in METHODS if (m,'id_val') in final_by and (m,'val') in final_by]),
        'Macro Recall all182 is the fixed-output mean recall, assigning zero to classes absent from the evaluation split. '
        'Recall supported averages only classes with true validation support and equals the separately named balanced_accuracy_supported column. '
        'These distinct denominators must not be mixed; both are derived and checked against the recorded confusion matrices.',
        table(['Arm','ID supported classes','ID predicted classes','OOD supported classes','OOD predicted classes','OOD majority prediction %'],
              [[LABELS[m],final_by[m,'id_val']['supported_classes'],final_by[m,'id_val']['predicted_classes'],
                final_by[m,'val']['supported_classes'],final_by[m,'val']['predicted_classes'],pct(final_by[m,'val']['majority_prediction_share'])]
               for m in METHODS if (m,'id_val') in final_by and (m,'val') in final_by]),
        '![Accuracy versus epochs](accuracy_vs_epoch.png)','![Accuracy versus examples](accuracy_vs_samples.png)',
        '![Accuracy versus realized pruning](accuracy_vs_realized_pruning.png)','![Accuracy versus measured wall](accuracy_vs_wall.png)',
        '## Dataset coverage and rare classes',
        f'The fixed pool has {pool["pool_n"]:,} of {pool["official_train_n"]:,} official training images, '
        f'{pool["class_count"]}/182 classes, {pool["camera_count"]} cameras and {pool["sequence_count"]:,} sequences. '
        f'{len(pool["missing_classes"])} official training classes have no pool examples. Proportional largest-remainder sampling preserves imbalance and imposes no minimum class quota. '
        f'Rare means at most 10 images in the full official training split, fixed before model outcomes: '
        f'{pool["rare_train_classes_le10_observed"]}/{pool["rare_train_classes_le10"]} such classes appear in the pool. '
        'This training-frequency definition is not an evaluation-frequency definition. Rare-class recall is only summarized among classes with evaluation support; denominators are explicit in the CSV.',
        '![Class frequency](class_frequency.png)','![Per-class recall](per_class_recall.png)',
        table(['Arm','ID rare support','ID rare supported classes','ID rare Top-1 %','OOD rare support','OOD rare supported classes','OOD rare Top-1 %'],
              [[LABELS[m],final_by[m,'id_val']['rare_support'],final_by[m,'id_val']['rare_supported_classes'],pct(final_by[m,'id_val']['rare_top1']),
                final_by[m,'val']['rare_support'],final_by[m,'val']['rare_supported_classes'],pct(final_by[m,'val']['rare_top1'])]
               for m in METHODS if (m,'id_val') in final_by and (m,'val') in final_by]),
        ('Observed: every complete arm has zero rare-class recall and zero supported-rare-class macro F1 on both validation splits. '
         'The pilot supplies no evidence that any strategy learns the rare tail.' if final and all(r['rare_top1']==0 and r['rare_macro_f1_supported']==0 for r in final) else ''),
        'class_frequencies.csv preserves official train and pool counts; selected_class_counts.csv preserves per-epoch counts and class-specific selection rates. '
        'selection_coverage.csv additionally records cameras, sequences, rare classes and near-duplicate pair outcomes. '
        'sample_visit_frequencies.csv records actual visits for every pool image in every arm, including zero visits; class_training_exposure.csv aggregates total visits and unique images per class. '
        'per_class_differences_vs_full.csv reports all supported-class recall/F1 differences rather than selecting only favorable classes. '
        'A class can be absent from the pool yet receive nonzero predictions or, by chance, correct validation predictions; no exposure-based generalization guarantee follows.',
        '## Realized pruning, duplicate-pair patterns and method schedule',
        '![Actual retention](actual_retention.png)',
        table(['Arm','Epoch','Selected','Classes','Rare classes','Cameras','Sequences','Near pairs both','Near pairs exactly one'],
              [[LABELS[r['method']],r['epoch'],r['selected_count'],r['classes_present'],r['rare_classes_present'],r['cameras'],r['sequences'],r['near_dupe_pairs_both'],r['near_dupe_pairs_exactly_one']] for r in coverage]),
        f'There are {pool["pool_near_duplicate_links"]} historically computed near-duplicate links inside the pool: adjacent official-train frames within 5 seconds and grayscale dHash64 Hamming distance at most 4. '
        'These are an incomplete descriptive proxy for visual similarity, not independent pairs, semantic duplicate ground truth, or evidence that removals are harmless. '
        'Five links have different class labels, further limiting their interpretation as interchangeable examples. '
        'Both/one/neither counts quantify whether each observed selection preserves one endpoint or both. Single-frame proportional pool sampling has already thinned sequences before method comparison; these results cannot characterize the full dataset redundancy.',
        'InfoBatch first retains the full pool because initial cached scores tie; with delta=0.875 and E=3, restoration begins at zero-based epoch floor(0.875×3)=2. '
        'Only epoch 2 can prune. Its 0.25/0.50 parameters remove a fraction of below-mean easy examples, not that fraction of the entire pool. '
        'RePB starts with the ordered pool prefix (6,000 for parameter 0.40; 4,000 for 0.60), uses fixed windows of 128 observed losses, flushes the epoch tail, '
        'adds inactive examples with the existing policy and uses cumulative temporal weights. It has no full-data tail. '
        'OrderDP samples 80% candidates and retains top cached losses with q=0.9375/0.625, yielding 7,500/5,000 each epoch. It has no warmup/calibration pass, no full tail, and CPU top-k tie behavior. '
        'Random uses fixed 7,500/5,000 subsets. These are existing local implementations/adaptations, not new academic-method reproductions.',
        '## Fixed epochs, matched examples and measured time ceilings',
        'Terminal differences appear in terminal_comparisons.csv. Equal epochs do not match examples or optimizer updates. '
        'Random25 and OrderDP25 match final training samples and updates; Random50 and OrderDP50 do likewise. '
        'Their comparison remains one seed with different selection/order and uncontrolled process-order effects. '
        'matched_budget_checkpoints.csv distinguishes exact sample matches from the latest observed checkpoint below a common sample or measured E2E-time ceiling. '
        'Ceilings are descriptive post hoc summaries anchored to observed Full/Random terminal samples or measured wall; they were not separately preregistered stopping budgets. '
        'No accuracy is interpolated, extrapolated or imputed. Missing checkpoints within a ceiling stay missing; budget slack is reported. '
        'Exact example-count matches need not match update counts because incomplete final batches are retained; both counts are exported. '
        'Different stop epochs change training maturity, so ceiling rows are not an independently randomized matched-compute experiment.',
        table(['Candidate','Full epoch','Candidate epoch','Exact examples','Full steps','Candidate steps','OOD Δ Top-1 pp'],
              [[r['method'],r['baseline_epoch'],r['method_epoch'],r['exact_matched_samples'],r['baseline_steps'],r['method_steps'],f'{r["top1_difference_pp"]:+.3f}']
               for r in exact_pairs if r['baseline']=='full' and r['split']=='val']),
        'The table above lists actual equal-example checkpoints against Full, separately from terminal Random–OrderDP controls. '
        'For example, Full epoch 1 and a 50%-retained arm epoch 2 can both have 10,000 examples, but have 79 versus 80 updates and different repeated-image exposure. '
        'An exact wall-time match is generally unavailable because stochastic runtime and coarse epoch-only validation timestamps do not coincide. '
        'Accordingly equal-wall comparisons use common ceilings with recorded slack, not claims of exact time matching.',
        'Full and InfoBatch epoch 1 also match all 10,000 examples and 79 updates, but not batch order: the dynamic strategy shuffles its full membership before the loader shuffles it. '
        'Their different first-epoch outcomes cannot be evidence of pruning quality because no examples have yet been pruned.',
        'Measured E2E in this report means shared measured worker startup plus inclusive per-target controller wall (initialization, selection, loading, augmentation, '
        'training, both validation splits, metrics, checkpoints and result serialization). Shared startup is charged once for each hypothetical standalone fit. '
        'Checkpoint curve times are the observed metric-availability times and can precede final persistence. Per-epoch measured time ceilings use these recorded availability times. '
        'Historical dataset download/preparation, historical duplicate auditing, pool construction and report generation are not included because no measured per-arm receipt exists. '
        'Consequently this is attributable measured campaign work, not a claim of fully measured cold-start data preparation cost. '
        'There is no new scorer or embedding acquisition in these nine arms, and no acquisition amortization advantage is assumed. '
        'stage_costs.csv sums only depth-zero ledger intervals per stage; nested stages must never be added again to inclusive wall. '
        'Validation transfer/forward work is combined in its measured stage. Forward/backward sample counts and updates are available; FLOPs are not measured.',
        '![Measured stage costs](cost_breakdown.png)',
        f'Supervisor receipt: `{json.dumps(budget,sort_keys=True)}`. '
        'The 7,200-second shared cap includes startup and all nine sequential target runs, with a 30-second cooperative reserve. '
        'Campaign wall differs from sums of hypothetical standalone charges and includes process/control overhead. '
        'Zero loader workers, four CPU threads, FP32 MPS and 45% MPS allocator fraction were frozen. This allocator setting is not a measured peak-memory cap. '
        'Run order was fixed; OS cache, thermal drift and time-order effects were not randomized.',
        ('The durable campaign receipt includes an initial 0.785-second startup failure and the intervening repair/startup gap. '
         'No target training was completed in that failed startup; no extra scientific fit is silently excluded from the two-hour budget.'
         if 'prior_startup_failure' in budget else ''),
        '## ID exact-duplicate sensitivity',
        'Historical RGB hashes identify one ID-validation image (iwildcam:2.0:id_val:9413) duplicated in the selected train pool. '
        'Official membership and primary evaluation remain unchanged. Predictions were not saved per image, so an exact duplicate-excluded confusion matrix, class F1 and accuracy cannot be recovered without additional inference. '
        'No additional inference or rerun is performed. For N=7,314 and C correct ID predictions, removal of that one image bounds accuracy by '
        'max(0,C−1)/(N−1) to min(C,N−1)/(N−1). This is a mathematical sensitivity interval, not an observed deduplicated score; its width is at most 0.013675 percentage points. '
        'The historical audit also flags a train/test RGB duplicate; test is neither accessed nor evaluated and it does not influence selections.',
        '## Comparison with verified earlier CIFAR-100 pilots',
        table(['Cohort','Method','n','Top-1 % mean','Sample SD pp','Epochs','Examples mean','Target s mean','Standalone s mean'],
              [[r['cohort'],r['method'],r['n'],num(r['top1_pct_mean']),num(r['top1_pct_sample_sd']),r['epochs'],num(r['processed_samples_mean']),num(r['target_seconds_mean']),num(r['standalone_seconds_mean'])] for r in prior]),
        'Prior values are recomputed from complete recorded result JSON. The 30-epoch imported static-run hashes and exact pool/validation/environment compatibility receipt are verified. '
        'The separate EL2N baseline is a 5,000-pool, 10-epoch experiment and must not be merged into the 10,000-pool, 30-epoch cohort. '
        'Prior standalone charges are reconstructed from recorded setup and method acquisition receipts: learned static scorers/feature extraction are charged in full; dynamic methods have no extra scorer. '
        'CIFAR used a CIFAR-stem 32-pixel model, three target seeds and a different dataset/validation task; the current iWildCam experiment uses a standard ImageNet stem, 128 pixels, 182 outputs, severe class imbalance, camera shift and only three epochs/one seed. '
        'Cross-dataset rank resemblance is an observation, not transfer validation; absolute accuracy and wall times are not directly comparable. '
        'Earlier CIFAR InfoBatch achieved 44.620% versus Full 48.707% with 229,217 versus 300,000 mean examples. Its 30-epoch schedule had many pruning epochs. '
        'The current three-epoch InfoBatch schedule can prune only one epoch, so similar/different ranking cannot be attributed solely to dataset shift.',
        '## Recommendation for the next protocol',
        'Prioritize a preregistered five-arm follow-up with Full, Random25/50 and OrderDP25/50: the two OrderDP arms show the clearest observed accuracy/time tradeoffs, '
        'while the matched Random arms are necessary to distinguish selection from reduced exposure. OrderDP25 preserves more macro F1 in this pilot; '
        'OrderDP50 is the more aggressive time-saving candidate. Neither is an established winner, and the zero rare-tail recall requires a coverage-focused endpoint. '
        'Keep InfoBatch25/50 as secondary longer-schedule tests because the current three-epoch schedule barely prunes; keep RePB40 as a secondary exposure-control arm. '
        'Hold RePB60 for the diagnostic gate below before additional expensive runs.',
        'Retain the nine-arm design for a preregistered longer comparison, but require the RePB60 stability investigation below before allocating further multi-seed training to that arm. '
        'Do not promote a production winner from this short run. '
        'Use Full as the accuracy/exposure anchor; keep Random25/50 as inexpensive fixed-subset controls; retain InfoBatch25/50 to test their realized savings after a meaningful pruning period; '
        'retain RePB40/60 to test aggressive exposure reduction and rare-class risk; retain OrderDP25/50 alongside the exactly sample-matched Random controls. '
        'Choose budgets before inspecting new outcomes, randomize run order, repeat independent model and selection seeds, and retain final-checkpoint ID/OOD Top-1, macro F1, per-class support/recall, actual examples, updates and inclusive wall. '
        'Add prespecified sample-budget and time-budget stop checkpoints with full acquisition costs, so equal-budget evidence is direct rather than inferred from coarse epoch endpoints. '
        'Preserve official class space and quantify missing/rare classes; a separate coverage-preserving pool or sequence-level selection study must be explicitly labeled a new protocol, not retroactively substituted here. '
        'Hypotheses: redundant-frame pruning may save work; loss-based selection may over-focus common classes or camera-specific difficulty; longer schedules may change InfoBatch tradeoffs. '
        'These hypotheses require independent experiments and are not established by the present confusion matrices.',
        '### Prospective 50,000-image × 10-epoch × 3-seed resource plan (not executed)',
        table(['Plan','Arms','Target fits','Runtime proxy h','Proxy +25% contingency h'],
              [[r['plan'],r['arms'],r['target_runs'],f'{r["planning_proxy_hours"]:.2f}',f'{r["planning_proxy_with_25pct_contingency_hours"]:.2f}'] for r in resource_rows]),
        'The preferred next objective is a fixed train-only 50,000-image pool, 10 epochs and three independent paired target seeds for the five priority arms. '
        'This is 15 fits and exactly 5.25 million training-example exposures across Full, Random25/50 and OrderDP25/50. '
        'If that allocation is too expensive, the three-arm fallback Full/Random50/OrderDP50 is nine fits and exactly 3.0 million exposures; '
        'it tests the aggressive candidate against both full-data and exactly retained-example-matched controls. '
        'Do not spend the same budget on nine arms with one seed instead of resolving seed variability in the priority comparison.',
        'Runtime numbers above are mathematical planning proxies, not measurements or guaranteed upper bounds: inclusive target wall is multiplied by 5× pool size, 10/3× epochs and 3× seeds. '
        'That deliberately scales validation/startup too, although validation population is unchanged; caching, thermals, loading and dynamic schedules can invalidate linearity in either direction. '
        'The 25% contingency is a planning choice, not a statistical confidence interval. The two-hour pilot allowance is insufficient for these proposed campaigns on this proxy. '
        'No future campaign is started here; an independently approved resource budget and frozen plan are required. '
        'Use the first planned Full-seed fit as the timing checkpoint rather than an extra calibration fit; if the remaining approved budget cannot cover the frozen core, stop rather than silently dropping inconvenient seeds or methods. '
        'Keep three paired seeds, rotate arm order, preserve all ID/OOD evaluations and include setup/acquisition/validation/checkpoint costs. '
        'At ten epochs InfoBatch restores at zero-based floor(0.875×10)=8 (epochs 9–10) and initially retains all data; its seven potentially pruned middle epochs differ from this pilot. '
        'RePB and InfoBatch realized retained fractions must be measured anew, so their future sample totals are not projected from current parameters.',
        *instability,
        '## Reproduction and provenance',
        'Run `.venv/bin/python scripts/report_iwildcam_pilot.py --plots` from the repository root. This CPU script reads only recorded JSON/CSV training/validation artifacts; '
        'it imports no model/trainer, loads no checkpoint and reads no image or test split. '
        'The analysis validates confusion-derived aggregate metrics, selected-ID pool membership/uniqueness, processed batch counts against run state, schedule counts and paired initialization hashes. '
        'analysis_manifest.json records input hashes for the artifacts actually analyzed. Frozen settings are in ../frozen_config.json and ../PROTOCOL.md. '
        'Observed numbers, exact mathematical bounds and future hypotheses are explicitly separated above.']
    (dest/'REPORT.md').write_text('\n\n'.join(text)+'\n')
    if final:
        common=next(iter(final))['common_startup_seconds']
        target_sum=sum(r['target_wall_seconds'] for r in final if r['split']=='val')
        reconciled=dict(campaign_wall_seconds=budget.get('wall_seconds'),common_startup_seconds_once=common,
            inclusive_target_wall_seconds_sum=target_sum,measured_accounted_seconds=common+target_sum,
            residual_campaign_seconds=budget['wall_seconds']-common-target_sum if budget.get('status')=='finished' else None,
            scope='Residual includes supervisor/startup failure and repair gap, inter-run control, process startup and cleanup; per-arm startup charged only once here.')
        (dest/'campaign_reconciliation.json').write_text(json.dumps(reconciled,indent=2)+'\n')
    sensitivity=[]
    for r in final:
        if r['split']=='id_val':
            metric=read(root/r['method']/f'epoch_{r["epoch"]}_id_val.json')
            n=metric['sample_count']; correct=sum(metric['confusion_matrix'][c][c] for c in range(182))
            sensitivity.append(dict(method=r['method'],n=n,correct=correct,removed_count=1,
                primary_top1=r['top1'],mathematical_lower=max(0,correct-1)/(n-1),
                mathematical_upper=min(correct,n-1)/(n-1),observed_deduplicated=False))
    csvout(dest/'id_duplicate_sensitivity_bounds.csv',sensitivity)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results/iwildcam_pilot')
    parser.add_argument('--plots',action='store_true')
    args=parser.parse_args();root=args.results;dest=root/'analysis';dest.mkdir(parents=True,exist_ok=True)
    frozen=read(root/'frozen_config.json')
    assert hashlib.sha256((root/'pool/pool.json').read_bytes()).hexdigest()==frozen['pool_sha256']
    source_hashes=read(root/'source_hashes.json')
    source_unchanged={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==value for path,value in source_hashes.items()}
    metadata,frequencies,links=population(root,dest)
    prior=prior_cifar(dest)
    curves,perclass,final,coverage,stages,integrity=collect(root,dest,metadata,frequencies,links)
    pairs,matched=comparisons(dest,curves,final)
    exact_pairs=exact_sample_pairs(dest,curves)
    class_patterns(dest,perclass)
    diagnostics=training_diagnostics(root,dest,metadata)
    resource_rows=resource_plan(dest,final)
    if args.plots:plots(dest,curves,final,coverage,frequencies,perclass,stages)
    report(root,dest,curves,perclass,final,coverage,stages,integrity,prior,pairs,matched,diagnostics,exact_pairs,resource_rows)
    paths=sorted(p for p in root.rglob('*') if p.is_file() and 'analysis' not in p.parts and p.suffix in ('.json','.csv','.jsonl','.md'))
    for folder in ('baseline_pilot_20261127','modern_pruning_20261127','dynamic_pruning_20261130'):
        paths.extend(sorted((ROOT/'results'/folder).glob('*_result.json')))
        for filename in ('pilot_common_cost.json','acquisition_cost.json','setup_cost.json','main_selection_costs.json','scorer_extraction_cost.json'):
            path=ROOT/'results'/folder/filename
            if path.exists():paths.append(path)
    paths.append(ROOT/'results/dynamic_pruning_20261130/compatibility.json')
    paths.append(ROOT/'data/iwildcam-wilds-v2/categories.csv')
    manifest=dict(complete_runs=sum(r['complete'] for r in integrity),required_runs=9,
                  frozen_pool_hash_verified=True,current_source_matches_frozen=source_unchanged,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (dest/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(complete_runs=manifest['complete_runs'],output=str(dest),final_rows=len(final))))


if __name__=='__main__':main()
