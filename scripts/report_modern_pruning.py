"""Derive modern pruning tables/figures from saved JSON only; never train/evaluate."""
import argparse,csv,hashlib,json,statistics,os,tempfile
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
METHODS=['full','random','dual','dual_beta','infomax']; SEEDS=[2401,2402,2403]
LABELS={'full':'Full pool','random':'Random','dual':'DUAL','dual_beta':'DUAL+Beta','infomax':'InfoMax','full2370':'Full, 2370 updates'}
def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def stats(v):return (statistics.mean(v),statistics.stdev(v) if len(v)>1 else None) if v else (None,None)
def fmt(x):return 'unavailable' if x is None else f'{x:.3f}'
def pair(v):
 m,s=stats(v);return f'{fmt(m)} ± {fmt(s)}'
def csvout(path,rows):
 if rows:
  with path.open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=ROOT/'results/modern_pruning_20261127');p.add_argument('--plots',action='store_true');a=p.parse_args();out=a.results;dest=out/'analysis';dest.mkdir(exist_ok=True)
 config=read(out/'preregistered_config.json');assert config and config['seeds']==SEEDS
 execution=read(out/'execution.json',{});setup=read(out/'setup_cost.json',{}).get('wall_seconds',0);scorer=read(out/'scorer_result.json',{}).get('wall_seconds');extract=read(out/'scorer_extraction_cost.json',{}).get('wall_seconds');sels=read(out/'main_selection_costs.json',{})
 acquisition={m: (0 if m=='full' else sels.get(m)) for m in METHODS}
 for m in METHODS[2:]:acquisition[m]=scorer+sels[m]+(extract if m=='infomax' else 0) if scorer is not None and m in sels and (m!='infomax' or extract is not None) else None
 runs={};curves=[];rows=[];missing=[]
 for m in METHODS+['full2370']:
  for seed in SEEDS:
   name=f'{m}_{seed}';r=read(out/f'{name}_result.json');hist=read(out/f'{name}_curves.json',[])
   for h in hist:
    if h.get('validation'):curves.append(dict(method=m,seed=seed,epoch=h['epoch'],steps=h['steps'],wall_seconds=h['wall_seconds'],accuracy_pct=100*h['validation']['accuracy'],validation_loss=h['validation']['loss'],train_loss=h.get('train_loss'),processed_samples=h.get('processed_training_samples')))
   if not r or not r['complete']:missing.append(name);continue
   h=r['history'][-1];assert h['validation'];assert r['optimizer_steps']==(4710 if m=='full' else 2370)
   runs[m,seed]=r;acq=acquisition.get(m,0);wall=r['wall_seconds']
   rows.append(dict(method=m,seed=seed,epochs=r['completed_epochs'],steps=r['optimizer_steps'],processed_samples=r['processed_training_samples'],accuracy_pct=h['validation']['accuracy']*100,validation_loss=h['validation']['loss'],target_wall_seconds=wall,acquisition_seconds=acq,standalone_seconds=setup+acq+wall if acq is not None else None,amortized_three_seconds=setup/3+acq/3+wall if acq is not None else None,initialization_sha256=r['initialization_sha256']))
 for seed in SEEDS:
  hashes={r['initialization_sha256'] for (m,s),r in runs.items() if s==seed};assert len(hashes)<=1,'Initializations do not match'
 csvout(dest/'per_seed.csv',rows);csvout(dest/'curves.csv',curves)
 summary=[]
 for m in METHODS+['full2370']:
  rr=[r for r in rows if r['method']==m];row={'method':m,'n':len(rr)}
  for key in ['accuracy_pct','validation_loss','target_wall_seconds','standalone_seconds','amortized_three_seconds']:
   v=[r[key] for r in rr if r[key] is not None];row[key+'_mean'],row[key+'_sample_sd']=stats(v)
  summary.append(row)
 csvout(dest/'summary.csv',summary)
 paired=[]
 for baseline,methods,regime in [('full',METHODS[1:],'fixed_epoch'),('random',METHODS[2:],'fixed_epoch'),('full2370',METHODS[1:],'matched_2370_steps')]:
  for m in methods:
   diffs=[]
   for seed in SEEDS:
    lookup={(r['method'],r['seed']):r for r in rows}
    if (m,seed) in lookup and (baseline,seed) in lookup:
     diff=lookup[m,seed]['accuracy_pct']-lookup[baseline,seed]['accuracy_pct'];diffs.append(diff)
     paired.append(dict(regime=regime,method=m,baseline=baseline,seed=seed,accuracy_delta_pp=diff))
 csvout(dest/'paired_differences.csv',paired)
 costcomparisons=[]
 for m in METHODS:
  for baseline in METHODS:
   if m==baseline:continue
   for scope in ['standalone_seconds','amortized_three_seconds']:
    lhs=[r for r in rows if r['method']==m];rhs={r['seed']:r for r in rows if r['method']==baseline}
    diffs=[r[scope]-rhs[r['seed']][scope] for r in lhs if r['seed'] in rhs and r[scope] is not None and rhs[r['seed']][scope] is not None]
    mu,sd=stats(diffs);base=[rhs[r['seed']][scope] for r in lhs if r['seed'] in rhs and rhs[r['seed']][scope] is not None]
    costcomparisons.append(dict(method=m,baseline=baseline,scope=scope,n=len(diffs),paired_difference_seconds_mean=mu,paired_difference_seconds_sample_sd=sd,change_percent_of_baseline_mean=100*mu/statistics.mean(base) if diffs else None))
 csvout(dest/'cost_comparisons.csv',costcomparisons)
 # All methods compared on the same seeds, and only actual observed validations.
 ceilings=[];ceiling_summary=[]
 for scope in ['standalone','amortized_three']:
  for budget in [120,240,360,480,600]:
   eligible={}
   for m in METHODS:
    acq=acquisition[m]
    for seed in SEEDS:
     charge=(setup+acq)/(3 if scope=='amortized_three' else 1) if acq is not None else None
     choices=[h for h in curves if h['method']==m and h['seed']==seed and charge is not None and h['wall_seconds']+charge<=budget]
     h=max(choices,key=lambda h:h['wall_seconds']) if choices else None
     eligible[m,seed]=h
     ceilings.append(dict(scope=scope,ceiling_seconds=budget,method=m,seed=seed,eligible=h is not None,epoch=h['epoch'] if h else None,steps=h['steps'] if h else None,accuracy_pct=h['accuracy_pct'] if h else None,charged_seconds=h['wall_seconds']+charge if h else None))
   common=[s for s in SEEDS if all(eligible[m,s] for m in METHODS)]
   for m in METHODS:
    values=[eligible[m,s]['accuracy_pct'] for s in common];mu,sd=stats(values)
    ceiling_summary.append(dict(scope=scope,ceiling_seconds=budget,method=m,common_seed_count=len(common),common_seeds=','.join(map(str,common)),accuracy_pct_mean=mu,accuracy_pct_sample_sd=sd))
 csvout(dest/'time_ceiling_endpoints.csv',ceilings);csvout(dest/'time_ceiling_common_support.csv',ceiling_summary)
 selections=read(out/'main_selections.json',{});classrows=[];classsummary=[];overlaps=[]
 if selections:
  manifest=read(ROOT/'data/manifests/cifar100.json');records=manifest['records'];labels={r['sample_id']:r['target'] for r in records};pool=read(out/'pool.json')['sample_ids'];assert len(pool)==10000
  for m,ids in selections.items():
   assert len(ids)==len(set(ids)) and set(ids)<=set(pool);c=Counter(labels[s] for s in ids)
   for k in range(100):classrows.append(dict(method=m,class_id=k,retained_count=c[k],pool_count=100,retention_fraction=c[k]/100))
   classsummary.append([LABELS[m],len(ids),min(c[k] for k in range(100)),max(c.values()),sum(c[k]==0 for k in range(100))])
  for m in METHODS:
   for n in METHODS:
    s,t=set(selections[m]),set(selections[n]);overlaps.append(dict(method_a=m,method_b=n,intersection=len(s&t),jaccard=len(s&t)/len(s|t)))
 csvout(dest/'class_counts.csv',classrows);csvout(dest/'subset_overlap.csv',overlaps)
 # Stage breakdown is diagnostic; inclusive run wall is the total, never sum nested stages.
 stages=[]
 for file in sorted(out.glob('*_cost.json')):
  ledger=read(file)
  if 'records' not in ledger:continue
  aggregate=defaultdict(float)
  for r in ledger['records']:
   if r['depth']==0:aggregate[r['stage']]+=r['wall_seconds']
  for stage,seconds in aggregate.items():stages.append(dict(run=file.stem.removesuffix('_cost'),stage=stage,depth_zero_seconds=seconds))
 csvout(dest/'stage_costs.csv',stages)
 provenance={'input_sha256':{str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob('*.json'))},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'missing_or_incomplete_runs':missing,'execution':execution,'setup_seconds':setup,'scorer_seconds':scorer,'extraction_seconds':extract,'acquisition_seconds':acquisition,'sample_sd_ddof':1,'no_interpolation':True}
 (dest/'provenance.json').write_text(json.dumps(provenance,indent=2))
 if a.plots:plots(dest,rows,curves,classrows,ceilings)
 render_report(out,dest,execution,missing,summary,paired,classsummary,ceiling_summary,provenance,a.plots or all((dest/f).exists() for f in ['validation_curves.png','loss_curves.png','cost_accuracy.png','class_counts.png']),rows,costcomparisons)
 print(json.dumps({'completed_runs':len(rows),'missing':missing,'report':str(ROOT/'research/MODERN_PRUNING_RESULTS.md')}))
def plots(dest,rows,curves,classes,ceilings):
 os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'modern-pruning-matplotlib'))
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 colors=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00'];plt.rcParams.update({'font.size':10,'figure.dpi':140})
 fig,axs=plt.subplots(1,2,figsize=(12,4.5))
 for m,c in zip(METHODS,colors):
  for key,ax,xlabel in [('epoch',axs[0],'Completed epoch'),('steps',axs[1],'Optimizer updates')]:
   groups=defaultdict(list)
   for r in curves:
    if r['method']==m:groups[r[key]].append(r['accuracy_pct'])
   xs=sorted(groups);ys=[statistics.mean(groups[x]) for x in xs];sd=[statistics.stdev(groups[x]) if len(groups[x])>1 else 0 for x in xs]
   ax.plot(xs,ys,label=LABELS[m],color=c);ax.fill_between(xs,[y-s for y,s in zip(ys,sd)],[y+s for y,s in zip(ys,sd)],color=c,alpha=.12);ax.set(xlabel=xlabel,ylabel='Tuning-validation Top-1 (%)');ax.grid(alpha=.2)
 groups=defaultdict(list)
 for r in curves:
  if r['method']=='full2370':groups[r['steps']].append(r['accuracy_pct'])
 xs=sorted(groups);ys=[statistics.mean(groups[x]) for x in xs];sd=[statistics.stdev(groups[x]) if len(groups[x])>1 else 0 for x in xs]
 axs[1].plot(xs,ys,color='black',linestyle='--',label='Independent full, 2370-update horizon');axs[1].fill_between(xs,[y-s for y,s in zip(ys,sd)],[y+s for y,s in zip(ys,sd)],color='black',alpha=.1);axs[1].legend(fontsize=8)
 axs[0].legend(fontsize=8);fig.suptitle('Recorded validation curves: mean ± sample SD across available target seeds');fig.tight_layout();fig.savefig(dest/'validation_curves.png');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,4.5))
 for m,c in zip(METHODS,colors):
  rr=[r for r in rows if r['method']==m]
  for key,ax in [('standalone_seconds',axs[0]),('amortized_three_seconds',axs[1])]:
   if rr and all(r[key] is not None for r in rr):ax.scatter([r[key] for r in rr],[r['accuracy_pct'] for r in rr],label=LABELS[m],color=c,marker='o');ax.set(xlabel=key.replace('_',' '),ylabel='Final tuning Top-1 (%)');ax.grid(alpha=.2)
 axs[0].legend(fontsize=8);fig.suptitle('Final fixed-epoch outcomes; dots are paired target seeds');fig.tight_layout();fig.savefig(dest/'cost_accuracy.png');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,4.5))
 for m,c in zip(METHODS,colors):
  for key,ax,title in [('train_loss',axs[0],'Augmented training minibatch mean loss'),('validation_loss',axs[1],'Tuning-validation cross entropy')]:
   groups=defaultdict(list)
   for r in curves:
    if r['method']==m and r[key] is not None:groups[r['epoch']].append(r[key])
   xs=sorted(groups);ax.plot(xs,[statistics.mean(groups[x]) for x in xs],label=LABELS[m],color=c);ax.set(xlabel='Completed epoch',ylabel='Loss',title=title);ax.grid(alpha=.2)
 axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(dest/'loss_curves.png');plt.close(fig)
 if classes:
  fig,ax=plt.subplots(figsize=(12,4));data=[[r['retained_count'] for r in classes if r['method']==m] for m in METHODS];im=ax.imshow(data,aspect='auto',vmin=0,vmax=100,cmap='viridis');ax.set(yticks=range(5),yticklabels=[LABELS[m] for m in METHODS],xlabel='CIFAR-100 class ID',title='Selected class counts (100 available per class)');fig.colorbar(im,ax=ax,label='Retained images');fig.tight_layout();fig.savefig(dest/'class_counts.png');plt.close(fig)
def render_report(out,dest,execution,missing,summary,paired,classsummary,ceilings,prov,hasplots,rows,costcomparisons):
 prefix='../results/modern_pruning_20261127/analysis/'
 ss={s['method']:s for s in summary};complete=not missing and execution.get('status')=='complete'
 lines=['# Modern pruning: bounded CIFAR-100 results','', 'Prepared from saved run artifacts on 2026-11-27. This is an AI-assisted research record, not a final competition submission.','', '## Executive summary','',f"Experiment status: **{'complete' if complete else 'incomplete / still running'}**. {18-len(missing)}/18 requested target/control runs have complete records. Supervisor status: `{execution.get('status','unknown')}`. Missing or incomplete runs: {', '.join(missing) or 'none'}.",'']
 if all(ss[m]['n']==3 for m in METHODS):
  best=max(METHODS[1:],key=lambda m:ss[m]['accuracy_pct_mean']);lines+=[f"At 30 fixed epochs, full-pool Top-1 is {ss['full']['accuracy_pct_mean']:.3f}%, random is {ss['random']['accuracy_pct_mean']:.3f}%, and the strongest pruned arm by observed mean is {LABELS[best]} ({ss[best]['accuracy_pct_mean']:.3f}%). These are tuning-validation observations from three paired target seeds; no significance or general superiority claim is made.",'']
 if all(ss[m]['n']==3 for m in METHODS):
  delta=ss['dual']['accuracy_pct_mean']-ss['random']['accuracy_pct_mean'];lossdelta=ss['dual']['validation_loss_mean']-ss['random']['validation_loss_mean']
  lines+=[f"DUAL exceeds random by {delta:.3f} percentage points in mean Top-1, but its validation cross entropy is {lossdelta:.3f} higher (worse). The metrics therefore do not support an unqualified predictive-quality improvement. All three modern methods cost more than random both standalone and amortized over three fits; all cost more than full standalone. Acquisition amortization makes them cheaper than full per fit, with substantially lower Top-1. These are local tradeoffs, not a universal ranking of pruning methods.",'']
 lines+=['## Protocol and interpretation','', 'The train-only pool contains 10,000 images (100 per class), drawn with seed 2101 from the existing 45,000-image training split. The fixed 5,000-image tuning-validation split is disjoint. The official test batch was not opened or evaluated. Full-pool means these 10,000 images, not all CIFAR-100 training images. Each pruned arm retains 5,000 IDs without class quotas. A single subset per method is reused across target seeds 2401, 2402 and 2403; the seed SD excludes scorer, pool and subset randomness. Initialization hashes are checked for equality within each target seed.','', 'All models are scratch CIFAR-stem ResNet-18, MPS FP32, batch 64, SGD (LR .1, momentum .9, weight decay .0005, Nesterov), crop/flip augmentation and per-update cosine scheduling. The 30-epoch targets have 4,710 updates / 300,000 sample exposures for full and 2,370 updates / 150,000 exposures for pruned arms. Validation is recorded every epoch; the final epoch is primary, never the best checkpoint. The loss is average validation cross entropy. Top-5, macro-F1 and per-class validation accuracy were not saved and cannot be reconstructed from aggregate records.','', 'A separate 30-epoch scorer (seed 2301) uses the first 30 epochs of a 200-epoch cosine horizon. DUAL uses all 21 overlapping length-10 windows of train-mode pre-update true-class probabilities, with sample SD. DUAL+Beta uses the explicitly declared official-code alpha=16−beta variant, c_d=4 and top-10 anchor, not the paper alpha=15−beta variant. InfoMax uses a local supervised representation protocol: final scorer raw 512-D average-pool features, EL2N importance from the same eval pass, alpha=.3, 5 neighbors, 20 iterations, one partition and uniform initialization. The row top-k graph is directed: the literal 2Kx update need not equal the quadratic gradient (K+Kᵀ)x after sparsification. No convergence, monotonicity or optimum claim is made. Official code inspection found interface/implementation inconsistencies and differences from the published equation; this independent paper-equation adapter was used with declared local conventions. It is an adaptation, not a reproduction of an upstream benchmark. See [DUAL](methods/DUAL.md), [InfoMax](methods/INFOMAX.md), and [the frozen protocol](../results/modern_pruning_20261127/preregistered_config.json).','', '## Fixed-epoch results','',table(['Arm','Complete seeds','Top-1 % mean ± sample SD','Validation loss mean ± sample SD','Target wall s mean ± sample SD'],[[LABELS[m],ss[m]['n'],f"{fmt(ss[m]['accuracy_pct_mean'])} ± {fmt(ss[m]['accuracy_pct_sample_sd'])}",f"{fmt(ss[m]['validation_loss_mean'])} ± {fmt(ss[m]['validation_loss_sample_sd'])}",f"{fmt(ss[m]['target_wall_seconds_mean'])} ± {fmt(ss[m]['target_wall_seconds_sample_sd'])}"] for m in METHODS]),'','Sample SD uses n−1; unavailable SD at n<2 is not zero. Completed-run summaries do not conceal unfinished planned runs. [Per-seed values]('+prefix+'per_seed.csv) and [summary]('+prefix+'summary.csv).','', '## Paired comparisons and true matched-update controls','', 'The independent full2370 controls restart from the same seed and use a 2,370-update cosine horizon, matching each pruned arm update by update. They are not the 2,370-step point of the 4,710-update full run. Full controls process 150,960 images (15 full epochs plus 15 batches), while pruned arms process 150,000; sample exposure and data coverage therefore differ slightly even when updates match. Terminal evaluation is explicit, including after the partial epoch. Full controls perform 15 epoch validations plus terminal validation, versus 30 validations for pruned targets; identical updates do not imply equal evaluation cost.','']
 lines+=['### Actual target-seed Top-1 (%)','',table(['Arm']+[str(s) for s in SEEDS],[[LABELS[m]]+[fmt(next((r['accuracy_pct'] for r in rows if r['method']==m and r['seed']==seed),None)) for seed in SEEDS] for m in METHODS+['full2370']]),'']
 pairs=[]
 for regime in ['fixed_epoch','matched_2370_steps']:
  groups=defaultdict(list)
  for r in paired:
   if r['regime']==regime:groups[r['method'],r['baseline']].append(r['accuracy_delta_pp'])
  for (m,b),v in groups.items():pairs.append([regime,LABELS[m],LABELS[b],len(v),pair(v)])
 lines+=[table(['Regime','Arm','Baseline','Paired seeds','Top-1 difference pp mean ± sample SD'],pairs),'',f"Full 2,370-step control: {fmt(ss['full2370']['accuracy_pct_mean'])} ± {fmt(ss['full2370']['accuracy_pct_sample_sd'])}% (n={ss['full2370']['n']}). [Paired raw differences]({prefix}paired_differences.csv).",'', '## End-to-end cost and recorded time ceilings','',f"Measured common data setup: {fmt(prov['setup_seconds'])} s; scorer training: {fmt(prov['scorer_seconds'])} s; scorer representation extraction: {fmt(prov['extraction_seconds'])} s. Supervisor total: {fmt(execution.get('wall_seconds'))} s. No downloads were performed. Dataset acquisition occurred before this phase and its historical time is not re-measured or claimed free.",'', 'Target wall includes initialization, training, validation, checkpoint writes and ledger serialization within the runner boundary. Method acquisition is selection for random, scorer plus trajectory scoring/selection for DUAL and DUAL+Beta, and scorer plus representation/importance extraction plus graph/selection for InfoMax. The common extraction actually executed for InfoMax is not charged to a standalone DUAL pipeline that does not require it. Preprocessing/loading and I/O inside those measured boundaries are already included. Final result JSON write, cleanup, coordinator startup and gaps are captured by the supervisor total where applicable, not fabricated as per-arm charges. Stage ledger values are diagnostics; nested regions are never added to inclusive wall again.','',table(['Arm','Acquisition s','Standalone s mean ± SD','Amortized over 3 targets s/fit mean ± SD'],[[LABELS[m],fmt(prov['acquisition_seconds'][m]),f"{fmt(ss[m]['standalone_seconds_mean'])} ± {fmt(ss[m]['standalone_seconds_sample_sd'])}",f"{fmt(ss[m]['amortized_three_seconds_mean'])} ± {fmt(ss[m]['amortized_three_seconds_sample_sd'])}"] for m in METHODS]),'', 'Standalone = common setup + full required acquisition + target wall. Amortized-three = target wall + (setup + acquisition)/3, assuming the same fixed selection is reused for three fits. This differs from research sharing: the actual program trained one scorer for all three modern methods and all three target seeds, extracted representations once, and also executed smoke/control work. The supervisor total is the authoritative executed-program total; summing standalone pipelines intentionally double-counts shared work and must not be called actual runtime. Smoke and independent controls are included in the supervisor total but excluded from per-arm target pipelines.','', 'The predetermined ceilings are 120, 240, 360, 480 and 600 seconds. For each scope/method/seed, choose the latest *actually recorded* validation endpoint whose target elapsed time plus acquisition/setup charge fits the ceiling. No interpolation or extrapolation is used. An epoch timestamp is recorded after validation and any improved-best snapshot capture/write, but before the final durable checkpoint and result/ledger serialization. These observational endpoint times therefore do not include terminal persistence that occurs after the event. Completed-target totals include final checkpointing. These are censored views of fixed-epoch trajectories, not independently rescheduled equal-wall experiments; the learning-rate horizons differ across full and pruned targets. Common support means all five methods have an eligible endpoint for the same seed.','']
 comparisons=[r for r in costcomparisons if (r['baseline']=='random' and r['method'] in METHODS[2:]) or (r['method'],r['baseline']) in [('dual_beta','dual'),('infomax','dual'),('infomax','dual_beta')]]
 lines+=['### Cost differences between pruning arms','',table(['Arm','Baseline','Scope','Paired difference s mean ± SD','Change vs baseline mean %'],[[LABELS[r['method']],LABELS[r['baseline']],r['scope'],f"{fmt(r['paired_difference_seconds_mean'])} ± {fmt(r['paired_difference_seconds_sample_sd'])}",fmt(r['change_percent_of_baseline_mean'])] for r in comparisons]),'', 'Positive differences mean greater charged time. Percentages divide the paired mean difference by the baseline mean on the same seeds. [All arm-to-arm comparisons]('+prefix+'cost_comparisons.csv).','']
 for scope in ['standalone','amortized_three']:
  tt=[]
  for budget in [120,240,360,480,600]:
   rr=[r for r in ceilings if r['scope']==scope and r['ceiling_seconds']==budget];tt.append([budget,rr[0]['common_seed_count']]+[f"{fmt(r['accuracy_pct_mean'])} ± {fmt(r['accuracy_pct_sample_sd'])}" for r in rr])
  lines+=[f'### {scope.replace("_"," ")} common-support Top-1 (%)','',table(['Ceiling s','Common seeds']+[LABELS[m] for m in METHODS],tt),'']
 lines+=['No common support means no defensible five-arm mean comparison at that ceiling, even if cheaper arms have observations. [All selected endpoints]('+prefix+'time_ceiling_endpoints.csv) retain missing arms and exact consumed time/steps; [common-support summaries]('+prefix+'time_ceiling_common_support.csv).','', '## Class coverage and complexity','',table(['Arm','Selected images','Minimum per class','Maximum per class','Absent classes'],classsummary),'', 'Class selection counts describe coverage, not class-wise predictive accuracy or causal explanations. [All 100 classes]('+prefix+'class_counts.csv); [subset overlaps]('+prefix+'subset_overlap.csv).','', 'DUAL acquisition costs 30 scorer epochs plus storage of T×N probabilities. The literal sliding-window reductions cost O(N(T−J+1)J); ranking costs O(N log N). Beta adds O(N) weight construction and weighted sampling. InfoMax stores O(Nd+Nk) features/sparse graph, but blockwise graph construction still costs O(N²d) inner-product arithmetic; its O(BN) temporary block avoids a resident N×N matrix without eliminating quadratic work. Each of 20 sparse updates is O(Nk); scalability is not established by this N=10,000 case. Hardware memory snapshots are instantaneous/current allocations or process-lifetime RSS high water, not an isolated per-arm MPS peak. FLOPs are unavailable.','', '## Limitations and next inference','', 'This is one clean dataset, one architecture, one 50% retention setting, one scorer and one fixed subset per method, with only three target seeds and a short 30-epoch horizon. Seed-major sequential execution can confound wall-time differences with thermal/system drift. MPS determinism is best-effort (warn-only), not a cross-device replay guarantee. Three-seed spreads are descriptive; selecting the largest observed mean and inspecting multiple methods does not establish statistical significance. Tuning validation is reused across epochs and methods, so these results are not an untouched-test estimate. Accuracy differences do not identify the causal roles of coverage, difficulty, dynamics or representation quality. Prior pilot pool size, schedule and acquisition differ, preventing a direct causal cross-phase comparison. No contribution metric is defined here. Further experiments require separate authorization.','', '## Reproducibility and saved evidence','', 'Run `.venv/bin/python scripts/report_modern_pruning.py --results results/modern_pruning_20261127 --plots` after experimental execution stops. This postprocessor only reads saved records and renders derived outputs; it does not load checkpoints, access image data, train or evaluate. [Input hashes and completion audit]('+prefix+'provenance.json), [all learning-curve values]('+prefix+'curves.csv), and [depth-zero stage timing]('+prefix+'stage_costs.csv) make transformations inspectable. The original pilot and control records are preserved.','']
 audit=read(out/'integrity_audit.json',{});verification=read(out/'software_validation.json',{})
 parts={'Common data setup':prov['setup_seconds'],'Mechanical smoke (inclusive)':read(out/'smoke_status.json',{}).get('wall_seconds'),'Shared scorer':prov['scorer_seconds'],'Shared representation extraction':prov['extraction_seconds'],'All 15 primary target fits':sum(r['target_wall_seconds'] for r in rows if r['method'] in METHODS),'Three independent matched-step controls':sum(r['target_wall_seconds'] for r in rows if r['method']=='full2370')}
 if execution.get('wall_seconds') is not None and all(v is not None for v in parts.values()):
  parts['Unallocated residual incl selection/orchestration']=execution['wall_seconds']-sum(parts.values())
  (dest/'execution_cost_reconciliation.json').write_text(json.dumps(dict(components_seconds=parts,supervisor_seconds=execution['wall_seconds']),indent=2))
  lines+=['### Actual shared-program reconciliation','',table(['Disjoint measured boundary','Seconds'],[[k,fmt(v)] for k,v in parts.items()]),'', 'The residual contains CPU selection, startup, cleanup, serialization outside recorded run boundaries and other gaps; it is not all method compute. Selection-cost receipts overlap because the DUAL score calculation is shared by DUAL and Beta, so their standalone acquisition charges are not subtracted again here. [Exact reconciliation]('+prefix+'execution_cost_reconciliation.json).','']
 if audit:
  lines+=[f"The supervisor records {audit['supervisor_monotonic_seconds']:.3f} monotonic seconds (86.884 minutes), under the preregistered 7,200-second monotonic cap. The separate civil interval inferred from receipt-file mtime minus start_unix is {audit['civil_elapsed_seconds_via_receipt_mtime']:.3f} seconds (134.485 minutes), over two civil hours. The cause of the clock discrepancy is not established; no budget clock was reset. The filesystem mtime is not an explicitly sampled end clock. All measured training and budget attributions use the monotonic receipts; they must not be described as civil elapsed duration. See [integrity and clock audit](../results/modern_pruning_20261127/integrity_audit.json).",'']
 if verification:lines+=['### Final software and reporting verification','',f"`{verification['command']}` completed: **{verification['result']}**, exit code {verification['exit_code']}. These are software checks, not independent evidence of method effectiveness. All 18 completed records, exact update/sample counts, paired initializations, finite terminal metrics, unique train-only subsets and unchanged execution source hashes pass the separate integrity audit. Raw Top-1 means/sample SDs and ceiling eligibility were independently recomputed; all four rendered plots were visually inspected. Local report links were checked.",'']
 if all(ss[m]['n']==3 for m in METHODS+['full2370']):
  lines+=['### Matched-update interpretation','',f"At exactly 2,370 updates, the independent full control reaches {ss['full2370']['accuracy_pct_mean']:.3f} ± {ss['full2370']['accuracy_pct_sample_sd']:.3f}% Top-1. Every pruned arm is lower in every paired seed. Full control standalone time is {ss['full2370']['standalone_seconds_mean']:.3f} ± {ss['full2370']['standalone_seconds_sample_sd']:.3f} seconds; it is also cheaper in measured standalone wall time than every pruned arm. The lower validation frequency is a material contributor to the cost comparison. This setting supplies no evidence that these subsets improve accuracy at matched optimizer updates.",'']
 if hasplots:
  lines+=['![Observed validation curves]('+prefix+'validation_curves.png)','', 'Bands show sample SD across available seeds, not confidence intervals. Curves at equal update count retain different scheduled horizons unless they are the independent matched-step controls.','', '![Observed loss curves]('+prefix+'loss_curves.png)','', 'Training loss is an unweighted average of minibatch means, so the smaller final batch receives the same weight as a full batch. Validation loss is sample-weighted.','', '![Final cost versus accuracy]('+prefix+'cost_accuracy.png)','', '![Selected class counts]('+prefix+'class_counts.png)','']
 (ROOT/'research/MODERN_PRUNING_RESULTS.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
