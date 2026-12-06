"""Reconstruct main-comparison measurements from immutable run artifacts on CPU.

Use a new destination for each snapshot. Live, uncommitted worker output is
excluded. The script never loads a model, checkpoint or image.
"""
import argparse
import csv
import gzip
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from report_iwildcam_pilot import LABELS, prior_cifar, table

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('full','random25','orderdp25','random50','orderdp50','infobatch50','repb40')
SEEDS = (302,303)
N = 129809
C = 182


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def write_csv(path, records):
    if not records:
        return
    with path.open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


class Population:
    def __init__(self):
        data = ROOT/'data/iwildcam-wilds-v2'
        self.labels = {s:{} for s in ('train','id_val','val')}
        cams, seqs, names = [], [], {}
        with (data/'metadata.csv').open(newline='') as source:
            for i,r in enumerate(csv.DictReader(source)):
                split = r['split']
                if split not in self.labels:
                    continue
                sid = f'iwildcam:2.0:{split}:{i}'
                self.labels[split][sid] = int(r['y'])
                names[r['filename']] = sid
                if split == 'train':
                    cams.append(int(r['location_remapped']))
                    seqs.append(int(r['sequence_remapped']))
        self.ids = tuple(self.labels['train'])
        self.index = {s:i for i,s in enumerate(self.ids)}
        self.target = np.array(list(self.labels['train'].values()))
        self.cams, self.seqs = np.array(cams),np.array(seqs)
        require(len(self.ids)==N and len(self.labels['val'])==14961 and len(self.labels['id_val'])==7314, 'split size')
        self.counts = np.bincount(self.target, minlength=C)
        self.rare = self.counts <= 10
        with (data/'categories.csv').open(newline='') as source:
            self.species = {int(r['y']):r['name'] for r in csv.DictReader(source)}
        prev = read(ROOT/'results/iwildcam_preparation/pixel_analysis.json')
        edges = prev['train_adjacent_sequence_proxy']['pairs']
        self.edges = np.array([(self.index[names[p['a']]], self.index[names[p['b']]]) for p in edges], dtype=np.int32)
        require(len(self.edges)==59732, 'unexpected historical train-only adjacent pair count')
        self.duplicate = {names[name] for g in prev['cross_split_exact_rgb_duplicates']
                          if 'id_val' in g['splits'] and 'train' in g['splits']
                          for name in g['filenames'] if name in names and names[name] in self.labels['id_val']}


def metrics(target,prediction,loss,pop):
    require(len(target)>0 and np.isfinite(loss).all(), 'empty evaluation or nonfinite loss')
    require(np.all((prediction>=0)&(prediction<C)), 'invalid predicted label')
    cm=np.bincount(target*C+prediction,minlength=C*C).reshape(C,C)
    support, predicted, correct = cm.sum(1),cm.sum(0),cm.diagonal()
    recall=correct/np.maximum(support,1)
    precision=correct/np.maximum(predicted,1)
    f1=2*correct/np.maximum(support+predicted,1)
    rare_obs=pop.rare[target]
    return dict(top1=correct.sum()/len(target), macro_f1=f1.mean(),
                macro_recall=recall.mean(), supported_recall=recall[support>0].mean(),
                union_macro_f1=f1[(support+predicted)>0].mean(), ce=float(loss.mean()),
                n=len(target), predicted_classes=int(np.sum(predicted>0)),
                rare_n=int(rare_obs.sum()),
                rare_top1=float(np.mean(prediction[rare_obs]==target[rare_obs])) if rare_obs.any() else None,
                rare_ce=float(np.mean(loss[rare_obs])) if rare_obs.any() else None,
                rare_recall=float(recall[pop.rare&(support>0)].mean()) if (pop.rare&(support>0)).any() else None), (cm,recall,precision,f1)


def eval_events(run, events, pop, identity, aggregate, species, sensitivity):
    for event in events:
        tag=event['tag']
        for split in ('id_val','val'):
            prefix=run/'evaluations'/f'{tag}_{split}'
            with np.load(prefix.with_suffix('.npz'), allow_pickle=False) as a:
                ids=list(map(str,a['sample_ids']))
                truth=a['targets'].astype(np.int64)
                pred=a['predictions'].astype(np.int64)
                loss=a['losses'].astype(np.float64)
            universe=pop.labels[split]
            require(len(ids)==len(universe) and set(ids)==universe.keys(), f'{prefix}: split ID mismatch')
            require(np.array_equal(truth,[universe[i] for i in ids]),f'{prefix}: validation targets')
            m,(cm,rec,prec,f1)=metrics(truth,pred,loss,pop)
            recorded=read(prefix.with_suffix('.json'))
            require(np.array_equal(cm,recorded['confusion_matrix']),f'{prefix}: confusion mismatch')
            for metric, reference in [('macro_f1','macro_f1'),('macro_recall','macro_recall'),('top1','top1_accuracy'),('ce','cross_entropy')]:
                require(np.isclose(m[metric],recorded[reference],atol=1e-6,rtol=1e-7),f'{prefix}: {metric}')
            key=dict(**identity,tag=tag,epoch=event['epoch'],steps=event['steps'],samples=event['samples'],
                     available_seconds=event['available_seconds'],split=split)
            aggregate.append(dict(**key,**m))
            for c in range(C):
                species.append(dict(**key,class_id=c,class_name=pop.species[c],train_n=pop.counts[c],
                                    support=cm[c].sum(),predicted=cm[:,c].sum(),tp=cm[c,c],
                                    recall=rec[c] if cm[c].sum() else None, precision=prec[c],f1=f1[c]))
            if split=='id_val':
                keep=np.array([i not in pop.duplicate for i in ids])
                m2,_=metrics(truth[keep],pred[keep],loss[keep],pop)
                sensitivity.append(dict(**key,excluded=int((~keep).sum()),**m2))


def selection_audit(run, pop, identity, event_counts, dest, upto):
    visits=np.zeros(N,dtype=np.int16)
    prev=np.zeros(N,dtype=bool)
    gap=np.zeros(N,dtype=np.int16)
    longest=np.zeros_like(gap)
    summaries=[]
    class_selections=[]
    stream=iter(rows(run/'processed_batches.jsonl'))
    steps=samples=0
    for epoch in range(1,upto+1):
        selection=read(run/f'epoch_{epoch}_selection.json')
        chosen=np.array([pop.index[k] for k in selection['sample_ids']])
        size=len(chosen)
        require(len(set(chosen))==size,'repeated selection')
        mask=np.zeros(N,dtype=bool)
        mask[chosen]=True
        seen=np.zeros_like(mask)
        done=0
        loss_max=0.
        last_size=0
        gradient_norms=[]
        weight_max=0.
        while done<size:
            batch=next(stream)
            idx=np.array([pop.index[k] for k in batch['sample_ids']])
            require(batch['epoch']==epoch and not seen[idx].any() and len(idx)==len(np.unique(idx)), 'batch epoch/repeat')
            require(mask[idx].all() and np.isfinite(batch['losses']).all(), 'batch membership/loss')
            require(len(batch['losses'])==len(idx),'loss count')
            seen[idx]=True
            done+=len(idx)
            steps+=1
            samples+=len(idx)
            require(int(batch['step'])==steps,'batch step')
            loss_max=max(loss_max,float(batch['mean_loss']))
            weight_max=max(weight_max,float(batch['weight_max']))
            if batch.get('grad_norm') is not None:
                gradient_norms.append(float(batch['grad_norm']))

            last_size=len(idx)
        require(np.array_equal(mask,seen),'processed/selected mismatch')
        require(event_counts[f'epoch_{epoch}']==(samples,steps),'endpoint total mismatch')
        counts=np.bincount(pop.target[chosen],minlength=C)
        for c,n in enumerate(counts):
            class_selections.append(dict(**identity,epoch=epoch,class_id=c,train_n=pop.counts[c],
                                 selected=int(n),fraction=n/pop.counts[c]))
        e=mask[pop.edges]
        summaries.append(dict(**identity,epoch=epoch,selected=size,retained=size/N,
            classes=int((counts>0).sum()),rare_classes=int(((counts>0)&pop.rare).sum()),rare_images=int(counts[pop.rare].sum()),
            cameras=len(np.unique(pop.cams[chosen])),sequences=len(np.unique(pop.seqs[chosen])),
            selected_previous=int((mask&prev).sum()),return_after_exclusion=int((mask&~prev&(visits>0)).sum()),
            first_exposure=int((mask&(visits==0)).sum()),near_both=int(e.all(1).sum()),
            near_one=int((e[:,0]!=e[:,1]).sum()),near_neither=int((~e).all(1).sum()),
            uniform_near_both=len(e)*size*(size-1)/(N*(N-1)), max_weighted_batch_loss=loss_max,last_batch_n=last_size,
            last_weighted_loss=batch['mean_loss'],max_training_weight=weight_max,
            sampled_gradient_n=len(gradient_norms),max_sampled_gradient_norm=max(gradient_norms,default=None)))
        visits+=mask
        gap=np.where(mask,0,gap+1)
        longest=np.maximum(longest,gap)
        prev=mask
    if upto==10:
        require(next(stream,None) is None,'extra processed batch after terminal')
    with gzip.open(dest/f"sample_frequencies_{identity['seed']}_{identity['arm']}.csv.gz",'wt',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sample_id','observed_epochs','visits','excluded_epochs','longest_exclusion_epochs'])
        w.writerows((sid,upto,int(v),upto-int(v),int(l)) for sid,v,l in zip(pop.ids,visits,longest))
    histogram=np.bincount(visits,minlength=upto+1)
    exposure=dict(**identity,completed_epochs=upto,never_seen=int(histogram[0]),
        unique_ever=int(N-histogram[0]),mean_visits=float(visits.mean()),
        visits_histogram_json=json.dumps(histogram.tolist()), longest_gap_epochs=int(longest.max()))
    return summaries,class_selections,samples,steps,exposure


def paired_tables(final, curves):
    paired, tta, budgets=[],[],[]
    by={(r['seed'],r['arm'],r['split']):r for r in final}
    for (seed,arm,split),r in by.items():
        baseline=by.get((seed,'full',split))
        if not baseline:
            continue
        diffs={k+'_delta_pp':100*(r[k]-baseline[k]) for k in ('top1','macro_f1','macro_recall')}
        saving=1-r['wall_seconds']/baseline['wall_seconds']
        gates=(diffs['top1_delta_pp']>=-1.,diffs['macro_f1_delta_pp']>=-.10,
               diffs['macro_recall_delta_pp']>=-.10,saving>=.1)
        paired.append(dict(seed=seed,arm=arm,split=split,**diffs,time_saving_pct=100*saving,
                           practical_success=all(gates) if split=='val' else None))
        if split!='val':
            continue
        points=sorted((x for x in curves if x['seed']==seed and x['arm']==arm and x['split']==split),
                      key=lambda x:x['available_seconds'])
        target=baseline['top1']-.01
        hit=next((i for i,x in enumerate(points) if x['top1']>=target),None)
        subst=[x for i,x in enumerate(points) if i and x['top1']>=target and points[i-1]['top1']>=target]
        tta.append(dict(seed=seed,arm=arm,target=target,status='reached' if hit is not None else 'right_censored',
                        prior_seconds=None if hit is None or hit==0 else points[hit-1]['available_seconds'],
                        first_seconds=None if hit is None else points[hit]['available_seconds'],
                        sustained_observation_seconds=subst[0]['available_seconds'] if subst else None,
                        last_observation_seconds=points[-1]['available_seconds']))
        for axis,bounds in [('time',[1800,2700]),('samples',[49152])]:
            key='available_seconds' if axis=='time' else 'samples'
            for bound in bounds:
                eligible=[x for x in points if x[key]<=bound]
                p=eligible[-1] if eligible else None
                budgets.append(dict(seed=seed,arm=arm,axis=axis,budget=bound,tag=p['tag'] if p else None,
                    actual=p[key] if p else None,slack=bound-p[key] if p else None,
                    steps=p['steps'] if p else None,top1=p['top1'] if p else None,
                    macro_f1=p['macro_f1'] if p else None))
    return paired,tta,budgets


def exact_pairs(curves):
    out=[]
    groups={}
    for r in curves:
        if r['split']=='val':
            groups.setdefault((r['seed'],r['samples']),[]).append(r)
    for (seed,samples),points in groups.items():
        for i,x in enumerate(points):
            for y in points[i+1:]:
                if x['arm']==y['arm']:
                    continue
                out.append(dict(seed=seed,samples=samples,arm_a=x['arm'],arm_b=y['arm'],
                     tag_a=x['tag'],tag_b=y['tag'],steps_a=x['steps'],steps_b=y['steps'],
                     equal_updates=x['steps']==y['steps'],top1_delta_b_minus_a_pp=100*(y['top1']-x['top1']),
                     macro_f1_delta_b_minus_a_pp=100*(y['macro_f1']-x['macro_f1'])))
    return out


def summarize_groups(final, paired):
    out=[]
    for arm in ARMS:
        for split in ('val','id_val'):
            subset=[r for r in final if r['arm']==arm and r['split']==split]
            matches=[r for r in paired if r['arm']==arm and r['split']==split]
            if not subset:
                continue
            row=dict(arm=arm,split=split,completed_seeds=len(subset),paired_to_full_n=len(matches))
            for key in ('top1','macro_f1','macro_recall','pruned','wall_seconds','samples','steps'):
                values=[r[key] for r in subset]
                row[key+'_mean']=statistics.mean(values)
                row[key+'_seed_sd']=statistics.stdev(values) if len(subset)>1 else None
            for key in ('top1_delta_pp','macro_f1_delta_pp','macro_recall_delta_pp','time_saving_pct'):
                row[key+'_mean']=statistics.mean(r[key] for r in matches) if matches else None
            row['pass_in_both_seeds']=all(x['practical_success'] for x in matches) if split=='val' and len(matches)==2 else None
            out.append(row)
    return out


def plot_all(dest,curves,final,tta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for fname,xkey,xlabel,points in [('epoch','epoch','Epoch',[r for r in curves if r['tag'].startswith('epoch_')]),
                                       ('cost','available_seconds','Time until result available (min)',curves),
                                       ('pruning','pruned','Actual pruning (%)',final)]:
        fig,ax=plt.subplots(2,2,figsize=(13,9),sharex='col')
        for col,split in enumerate(('id_val','val')):
            for row,metric in enumerate(('top1','macro_f1')):
                a=ax[row,col]
                for k,arm in enumerate(ARMS):
                    for seed in SEEDS:
                        part=sorted((r for r in points if r['seed']==seed and r['arm']==arm and r['split']==split),
                                    key=lambda r:r[xkey])
                        if not part:
                            continue
                        scale=100 if xkey=='pruned' else (1/60 if xkey=='available_seconds' else 1)
                        a.plot([v[xkey]*scale for v in part],[100*v[metric] for v in part],color=f'C{k}',
                               marker='o' if seed==302 else 'x',markersize=3,
                               linestyle=('none' if xkey=='pruned' else ('-' if seed==302 else '--')),
                               label=f'{LABELS[arm]} · {seed}')
                a.set(title=f'{"ID" if split=="id_val" else "OOD"} · {metric}',ylabel='%',xlabel=xlabel)
                a.grid(alpha=.25)
        handles,labels=ax[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
        fig.tight_layout(rect=(0,.12,1,1))
        fig.savefig(dest/f'accuracy_vs_{fname}.png',dpi=145)
        plt.close(fig)
    if tta:
        fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
        for a,seed in zip(axes,SEEDS):
            measured=[x for x in tta if x['seed']==seed]
            for r in measured:
                success=r['first_seconds'] is not None
                minutes=(r['first_seconds'] if success else r['last_observation_seconds'])/60
                a.scatter(minutes,LABELS[r['arm']],marker='o' if success else '>',color='C0' if success else 'C3')
            a.set(title=f'Seed {seed}',xlabel='Minutes (circle: reached target; triangle: last observation below target)')
            a.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(dest/'time_to_target.png',dpi=145)
        plt.close(fig)


def report(dest,status,final,groups,paired,tta,coverage,stages,prior,budgets,memory,visits,flags):
    pct=lambda v:f'{100*v:.3f}'
    title='Completed main comparison' if len(final)==28 else 'Partial main comparison'
    lines=[f'# iWildCam: {title}', '',
           f"I recorded terminal results for **{len(final)//2}/14** runs. Campaign status: {status.get('status','unknown')}.",
           '', 'I trained ResNet-18 from scratch for 10 epochs on MPS in FP32 at 128×128 pixels with batches of 128. '
           'Every comparison began with all 129,809 eligible training images. I used SGD with a constant learning rate of 0.1, '
           'momentum of 0.9 and weight decay of 0.0005. The model/selection seed pairs were 302/402 and 303/403. '
           'I evaluated 7,314 ID validation images and 14,961 OOD validation images from unseen cameras. '
           'I report the final epoch in each run, even when an earlier checkpoint scored higher.',
           '', '## Final checkpoint', '',
           table(['Seed','Method','Presentations','Updates','Pruned %','Time (s)','ID Top-1 %','OOD Top-1 %','OOD F1 %','OOD Recall %'],
                 [[r['seed'],LABELS[r['arm']],r['samples'],r['steps'],pct(r['pruned']),f"{r['wall_seconds']:.1f}",
                    pct(next(x['top1'] for x in final if x['split']=='id_val' and x['arm']==r['arm'] and x['seed']==r['seed'])),
                    pct(r['top1']),pct(r['macro_f1']),pct(r['macro_recall'])] for r in final if r['split']=='val']),
           '', 'I paired each run with Full under the same seed. I required OOD Top-1 loss of at most 1.00 percentage point, losses in 182-class Macro F1 and Macro Recall of at most 0.10 points each, and a time saving of at least 10%. Two seeds cannot establish statistical equivalence.',
           '', table(['Method','Complete pairs','Mean Δ Top-1 (pp)','Mean Δ F1 (pp)','Mean Δ Recall (pp)','Mean time saving %','Passed both seeds'],
                    [[LABELS[r['arm']],r['paired_to_full_n'],*[f"{r[k]:.3f}" if r[k] is not None else '—' for k in
                    ['top1_delta_pp_mean','macro_f1_delta_pp_mean','macro_recall_delta_pp_mean','time_saving_pct_mean']],
                     {True:'Yes',False:'No',None:'Incomplete'}[r['pass_in_both_seeds']]]
                     for r in groups if r['split']=='val' and r['arm']!='full']),
           '', '## Budget and time to target','',
           'For each seed, I set the target one percentage point below the final OOD Top-1 of Full. The exact crossing time between validations is unknown. Runs that never reach the target are right-censored. Separate tables give exact matched sample budgets, update counts and unused time under the 30- and 45-minute caps. A blank cell means no result was available within the cap.',
           '',table(['Seed','Method','Full target %','First observed crossing (min)','Last observation (min)'],
               [[r['seed'],LABELS[r['arm']],pct(r['target']),
                 f"{r['first_seconds']/60:.2f}" if r['first_seconds'] is not None else 'Not reached',
                 f"{r['last_observation_seconds']/60:.2f}"] for r in tta]),
           '', '## Interpretation limits','',
           'I counted training presentations, distinct images, optimizer updates and elapsed time separately. I averaged F1 and recall across all 182 classes, assigning zero to an undefined class contribution. I also recorded recall among classes with validation support. I defined a rare class as one with at most 10 training images. Individual recall estimates with little support are uncertain.',
           '', 'From the selection records I counted sequences and cameras covered each epoch, nearby frame pairs retained together, excluded frames and frames that re-entered training. These observations cannot isolate the causal effect of similarity or selection. A separate sensitivity table excludes the preidentified ID validation record matching a training image.',
           '', 'In the earlier CIFAR-100 study I used 10,000 images, three seeds and 30 epochs. Top-1 was 48.707% for Full, 44.620% for InfoBatch, 38.773% for RePB and 32.673% for OrderDP. The model stem, resolution, class balance and budgets differed, so I did not pool accuracy or time across the two studies.',
           '', '## Supporting records','',
           'This analysis directory contains the generated tables and any plots. I reconstructed confusion matrices from prediction files and checked the official validation IDs and labels. I generated this report without training, inference or reading test images. SHA-256 hashes allow file-integrity checks; they do not authenticate the records as digital signatures would.']
    if final:
        quality = sorted((r for r in groups if r['split']=='val' and r['arm']!='full'),
                         key=lambda r:r['time_saving_pct_mean'] if r['time_saving_pct_mean'] is not None else -1e9, reverse=True)
        eligible = [r for r in quality if r['pass_in_both_seeds'] is True]
        if eligible:
            summary = ('The following settings met all four thresholds on both seeds, ordered by mean time saved: ' +
                       ', '.join(f"{LABELS[r['arm']]} ({r['time_saving_pct_mean']:.2f}%)" for r in eligible) +
                       '. I would prioritize these settings for further work on independent seeds and stability.')
        elif len(final)==28:
            summary = ('No setting met all four thresholds on both seeds. '
                       'I therefore could not establish a speedup meeting the main quality target. '
                       'I kept the original margins and examined which seed, quality or timing criteria each run missed.')
        else:
            summary = 'I report the completed pairs separately. A method with a missing seed has no two-seed verdict.'
        lines.extend(['', '## Findings and next step', '', summary,
                      '', 'I kept each seed separate in paired.csv, which reports the quality differences and time saving for each pair. '
                      'I used the tolerances set after the pilot. With two seeds and ten epochs, '
                      'I cannot establish convergence or generalization to all data distributions.'])
        ood = [r for r in final if r['split']=='val']
        lines.extend(['',table(['Seed','Method','Rare-class images','Rare Top-1 %','Recall on supported rare classes %','Classes predicted'],
            [[r['seed'],LABELS[r['arm']],r['rare_n'],pct(r['rare_top1']),pct(r['rare_recall']),r['predicted_classes']] for r in ood])])
        if coverage:
            lines.extend(['', '## Selection behavior', '',
                          table(['Seed','Method','Retained at epoch 10 %','Classes seen','Cameras','Sequences',
                                 'Nearby pairs retained together','Expected under random selection','Returned after exclusion'],
                          [[r['seed'],LABELS[r['arm']],pct(r['retained']),r['classes'],r['cameras'],r['sequences'],
                            r['near_both'],f"{r['uniform_near_both']:.0f}",r['return_after_exclusion']]
                            for r in coverage if r['epoch']==10]),
                          '', 'InfoBatch uses the full set initially when scores are equal and restores it for the last two epochs. '
                          'RePB uses a window to select examples and reweights them. OrderDP keeps a fixed count each epoch, '
                          'but the selected IDs can change. I measured each method along its own training trajectory.'])
        if stages:
            groups_cost={'Data loading':['data_loading'],'Training compute':['transfer','forward','backward','optimizer'],
                         'Scoring and selection':['selection','observation'],'ID + OOD':['validation_loading','validation_inference','validation_metrics'],
                         'Recording and diagnostics':['checkpoint','recording','diagnostics']}
            lines.extend(['','## Time breakdown (seconds)','',
                          table(['Seed','Method',*groups_cost.keys()],
                                [[r['seed'],LABELS[r['arm']],*[f"{sum(s['seconds'] for s in stages if s['arm']==r['arm'] and s['seed']==r['seed'] and s['stage'] in fields):.1f}"
                                  for fields in groups_cost.values()]] for r in ood]),
                          '', 'I report individual stage timers separately from end-to-end elapsed time. '
                          'memory.csv separates MPS driver memory, MPS allocations and process RSS. These quantities overlap on unified memory. '
                          'I did not control operating system caches, execution order or thermal state.'])
    if final:
        observed={(r['arm'],r['seed']):r for r in final if r['split']=='val'}
        effects=[]
        for seed in SEEDS:
            for suffix in ['25','50']:
                random=observed.get((f'random{suffix}',seed))
                order=observed.get((f'orderdp{suffix}',seed))
                if random and order:
                    require((order['samples'],order['steps'])==(random['samples'],random['steps']), 'unmatched randomized control')
                    effects.append([seed,suffix,order['samples'],order['steps'],
                        f"{100*(order['top1']-random['top1']):+.3f}",
                        f"{100*(order['macro_f1']-random['macro_f1']):+.3f}",
                        f"{(order['wall_seconds']-random['wall_seconds'])/60:+.2f}"])
        lines.extend(['','## Random and OrderDP with matched presentations and updates','',
            table(['Seed','Pruning %','Image presentations','Optimizer updates','OOD Top-1 difference (pp)',
                   'OOD Macro F1 difference (pp)','Time difference (min)'],effects),
            '', 'I subtracted Random from OrderDP. The methods processed the same number of presentations and updates, '
                'although the frames and their order differed. '
                'In the pilot, OrderDP gained 4.986 OOD Top-1 points at 25% pruning and 2.507 points at 50%. '
                'Training duration, dataset size and seeds also changed between the pilot and main study.'])
        summar={ (r['arm'],r['seed'],r['budget']):r for r in budgets }
        cash=[]
        for arm,seed in observed:
            if (arm,seed,49152) not in summar:
                continue
            keys=[summar[arm,seed,b] for b in (49152,1800,2700)]
            cash.append([seed,LABELS[arm],*[pct(r['top1']) if r['top1'] is not None else '—' for r in keys],
                *[f"{r['slack']:.0f}" if r['slack'] is not None else '—' for r in keys[1:]]])
        if cash:
            lines.extend(['',table(['Seed','Method','OOD Top-1 at 49,152 presentations %','OOD Top-1 at 30 min %','OOD Top-1 at 45 min %',
                              'Unused time at 30 min (s)','Unused time at 45 min (s)'],cash),
                  '', 'Each cell gives the last validation result available under that cap. The rightmost columns show how much time '
                      'was left when the latest eligible result became available, including runs that ended early.'])
        kinds=[('Top-1','top1_delta_pp',-1.),('Macro F1','macro_f1_delta_pp',-.1),
               ('Macro Recall','macro_recall_delta_pp',-.1),('Time','time_saving_pct',10.)]
        gates=[]
        for r in paired:
            if r['split']!='val' or r['arm']=='full':
                continue
            failed=', '.join(label for label,field,threshold in kinds if r[field]<threshold)
            gates.append([r['seed'],LABELS[r['arm']],*[f"{r[field]:+.3f}" for _,field,_ in kinds],failed or 'Passed'])
        lines.extend(['','## Prespecified practical thresholds','',table(
            ['Seed','Method','Δ Top-1 (pp)','Δ F1 (pp)','Δ Recall (pp)','Time saved %','Missed criterion'],gates)])
        lines.extend(['','## Sample frequency and stability','',
            table(['Seed','Method','Never seen','Seen at least once','Mean visits','Longest exclusion (epochs)'],
                  [[v['seed'],LABELS[v['arm']],v['never_seen'],v['unique_ever'],f"{v['mean_visits']:.2f}",v['longest_gap_epochs']] for v in visits]),
            '', 'Number of epochs flagged by the stability rule: ' +
                str(sum(f['stability_events'] for f in flags)) +
                '. I flagged an epoch when OOD cross-entropy more than doubled from the previous epoch and Top-1 fell by at least '
                '10 percentage points. This count cannot establish the cause of a fluctuation.'])
        if memory:
            lines.extend(['',f"Across memory samples, the highest observed MPS driver allocation was "
                          f"{max(r['max_sampled_mps_driver_bytes'] for r in memory)/2**30:.2f} GiB, "
                          f"and the maximum process RSS high-water mark was {max(r['max_worker_rusage_rss'] for r in memory)/2**30:.2f} GiB. "
                          "Sampled allocations and RSS measure different quantities."])
        if all((arm,seed) in observed for arm in ['full','random25','orderdp25','random50','orderdp50','infobatch50'] for seed in SEEDS):
            diff=lambda arm,seed,metric: 100*(observed[arm,seed][metric]-observed['full',seed][metric])
            perc=lambda arm,seed: 100*(1-observed[arm,seed]['wall_seconds']/observed['full',seed]['wall_seconds'])
            lines.extend(['', '## Interpreting the paired results','',
                f"Random 25% improved OOD Top-1 on both seeds; I measured time savings of {perc('random25',302):.1f}% and "
                f"{perc('random25',303):.1f}%, respectively. On seed 303, the Macro Recall change was "
                f"{diff('random25',303,'macro_recall'):+.3f} points against a margin of −0.10. "
                "Rounding the table or averaging the seeds would hide this difference.",
                '',f"Relative to Full, OrderDP 50% changed OOD Top-1 by {diff('orderdp50',302,'top1'):+.3f} points on seed 302 and "
                f"{diff('orderdp50',303,'top1'):+.3f} on seed 303. At the final epoch I could also compare it with Random controls "
                "that had the same presentation and update counts. Along with the selection score, "
                "the distribution of repeat exposures and the batch order changed.",
                '',f"InfoBatch changed OOD Top-1 relative to Full by {diff('infobatch50',302,'top1'):+.3f} points on seed 302 and "
                f"{diff('infobatch50',303,'top1'):+.3f} on seed 303. Reporting both values shows how the same nominal setting "
                "gave opposite outcomes. I used only the 0.40 setting for RePB in the main study, so this comparison "
                "cannot explain the instability at 0.60 in the pilot.",
                '', 'Reaching the target once does not guarantee the same accuracy at later checkpoints. '
                'When the first measurement is above target, the lower time bound of that crossing is unobserved. '
                'I report time to two consecutive qualifying measurements separately in time_to_target.csv. '
                'Shorter training, an earlier crossing and adequate final quality answer different questions.'])
        n_preds=sum(r['n'] for r in final)
        lines.extend(['',f"The campaign took {status.get('elapsed_seconds',0)/3600:.3f} hours. "
                      f"The completed runs produced {n_preds:,} terminal validation predictions. "
                      "The time includes all attempts within the 24-hour cap. I generated this report separately on CPU."])
    figures=[('accuracy_vs_epoch.png','Accuracy and Macro F1 by epoch'),
             ('accuracy_vs_pruning.png','Results by actual pruning fraction'),
             ('accuracy_vs_cost.png','Accuracy and Macro F1 by elapsed time'),
             ('time_to_target.png','Time to the predefined OOD target')]
    if any((dest/f).is_file() for f,_ in figures):
        lines.extend(['','## Figures',''])
        for f,label in figures:
            if (dest/f).is_file():
                lines.extend([f'![{label}]({f})',''])
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'results/iwildcam_main')
    parser.add_argument('--dest',type=Path,help='New immutable report directory; default ROOT/analysis')
    parser.add_argument('--plots',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    status=read(root/'campaign_status.json')
    target=(args.dest or root/'analysis').resolve()
    if target.exists():
        raise FileExistsError(f'Preserving {target}; use --dest for a new report.')
    import tempfile
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='.main-analysis-') as tmp:
        dest=Path(tmp)/'artifacts'
        dest.mkdir()
        pop=Population()
        stages,curves,final,coverage,classes,perclass,sensitivity,integrity=[],[],[],[],[],[],[],[]
        visits=[]
        flags=[]
        inputs=set()
        hashes={}
        for seed in SEEDS:
            for arm in ARMS:
                run=root/f'seed{seed}'/arm
                receipt=next((r for r in status['runs'] if r['seed']==seed and r['arm']==arm),{})
                result_path=run/'result.json'
                result=read(result_path) if result_path.is_file() else {}
                complete=result.get('status')=='completed' and receipt.get('status')=='completed'
                stopped=status.get('status') not in {'running','starting'} and receipt.get('status') not in {'running','pending'}
                if not complete and (not stopped or not (run/'events.jsonl').exists()):
                    continue
                identity=dict(seed=seed,arm=arm)
                events=list(rows(run/'events.jsonl'))
                lookup={e['tag']:(int(e['samples']),int(e['steps'])) for e in events}
                upto=max([int(k[6:]) for k in lookup if k.startswith('epoch_')]+[0])
                require(len(lookup)==len(events) and all(f'epoch_{i}' in lookup for i in range(1,upto+1)), 'event sequence')
                if complete:
                    config=read(run/'configuration.json')
                    require(config['seed']==seed and config['selection_seed']==seed+100 and config['arm']==arm
                            and config['device']=='mps' and config['precision']=='float32' and config['epochs']==10
                            and config['batch_size']==128 and config['resolution']==128,'run configuration')
                    initial=result['initialization_sha256']
                    require(initial==config['initialization_sha256'],'model config hash')
                    require(hashes.setdefault((seed,'pool'),config['pool_sha256'])==config['pool_sha256'],'paired order')
                    require(hashes.setdefault(seed,initial)==initial,'paired initialization mismatch')
                    require(upto==10 and lookup.get('sample_49152')==(49152,384),'terminal epoch/sample milestone')
                    require('time_30m' in lookup or result['wall_seconds']<1800,'missing 30 minute milestone')
                eval_events(run,events,pop,identity,curves,perclass,sensitivity)
                cv,cls,samples,steps,exposure=selection_audit(run,pop,identity,lookup,dest,upto)
                visits.append(exposure)
                coverage.extend(cv)
                classes.extend(cls)
                if not complete:
                    continue
                require((samples,steps)==(result['samples'],result['steps']),'worker terminal totals')
                flags.append(dict(**identity,stability_events=len(result['instability_flags']),
                    tags=json.dumps(result['instability_flags'])))
                for key,val in result['stage_seconds'].items():
                    stages.append(dict(**identity,stage=key,seconds=val))
                wall=receipt['attempt_seconds']
                require(wall >= result['wall_seconds']-.1,'negative finalization overhead')
                for r in curves:
                    if r['seed']==seed and r['arm']==arm and r['tag']=='epoch_10':
                        final.append(dict(**r,wall_seconds=wall,pruned=1-samples/(10*N)))
                integrity.append(dict(**identity,processed_samples=samples,steps=steps,init_sha256=initial,
                    worker_wall_seconds=result['wall_seconds'],charged_wall_seconds=wall,events=len(events),status='PASS'))
                inputs.update([result_path,run/'configuration.json',run/'events.jsonl',run/'processed_batches.jsonl',run/'memory.jsonl'])
                inputs.update((run/'evaluations').glob('*'))
                inputs.update(run.glob('epoch_*_selection.json'))
        paired,tta,budgets=paired_tables(final,curves)
        groups=summarize_groups(final,paired)
        for filename,records in [('curves',curves),('per_class',perclass),('terminal',final),('aggregate',groups),
                ('duplicate_sensitivity',sensitivity),('selection_coverage',coverage),('class_exposure',classes),
                ('stage_costs',stages),('matched_budgets',budgets),('time_to_target',tta),('paired',paired),
                ('exact_sample_pairs',exact_pairs(curves)),('integrity',integrity),('sample_frequency_summary',visits),('stability_flags',flags)]:
            write_csv(dest/f'{filename}.csv',records)
        resource_summary=[]
        host=list(rows(root/'resource.jsonl')) if (root/'resource.jsonl').is_file() else []
        for entry in status['runs']:
            arm,seed=entry['arm'],entry['seed']
            path=root/f'seed{seed}'/arm/'memory.jsonl'
            if not path.is_file():
                continue
            subset=[r for r in host if r.get('arm')==arm and r.get('seed')==seed]
            process=list(rows(path))
            if not process:
                continue
            def stat(records,field,fn):
                return fn((r[field] for r in records if r.get(field) is not None),default=None)
            resource_summary.append(dict(seed=seed,arm=arm,worker_memory_samples=len(process),
                max_sampled_mps_driver_bytes=stat(process,'mps_driver_bytes',max),
                max_sampled_mps_allocated_bytes=stat(process,'mps_allocated_bytes',max),
                max_worker_rusage_rss=stat(process,'max_rss_bytes',max),
                max_sampled_process_rss_bytes=stat(subset,'process_rss_bytes',max),
                max_sampled_pressure_level=stat(subset,'memory_pressure_level',max),
                min_disk_free_bytes=stat(subset,'disk_free_bytes',min)))
        write_csv(dest/'memory.csv',resource_summary)
        write_csv(dest/'campaign_runs.csv',status['runs'])
        prior=prior_cifar(dest)
        if args.plots and final:
            plot_all(dest,curves,final,tta)
        report(dest,status,final,groups,paired,tta,coverage,stages,prior,budgets,resource_summary,visits,flags)
        inputs.update([p for p in [root/'frozen_config.json',root/'budget.json',root/'PROTOCOL.md',root/'source_hashes.json'] if p.exists()])
        if status.get('status') in {'completed','time_limit','interrupted'}:
            inputs.update(p for p in [root/'attempt_receipts.json',root/'attempts.jsonl',root/'resource.jsonl'] if p.is_file())
        evidence=[ROOT/'data/iwildcam-wilds-v2/metadata.csv', ROOT/'data/iwildcam-wilds-v2/categories.csv',
                  ROOT/'results/iwildcam_preparation/pixel_analysis.json',Path(__file__).with_name('report_iwildcam_pilot.py')]
        for folder in ['modern_pruning_20261127','dynamic_pruning_20261130','baseline_pilot_20261127']:
            evidence.extend((ROOT/'results'/folder).glob('*result.json'))
            evidence.extend((ROOT/'results'/folder).glob('*cost.json'))
            evidence.extend((ROOT/'results'/folder).glob('compatibility.json'))
        manifest=dict(prior_data_and_code_hashes={str(p.relative_to(ROOT)):fingerprint(p) for p in sorted(set(evidence))},
             completed_runs=len(integrity),all_runs=14,reporter_sha256=fingerprint(Path(__file__)),
             inputs={str(p.relative_to(root)):fingerprint(p) for p in sorted(inputs) if p.is_file()},
             outputs={p.name:fingerprint(p) for p in sorted(dest.iterdir())},
             supervisor_status_snapshot=status)
        (dest/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2))
        dest.rename(target)
    print(f'Wrote {target}, terminal arms {len(integrity)}/14')


if __name__=='__main__':
    main()
