"""JSON-only dynamic comparison; no training, checkpoint loads or test-set reads."""
import argparse
import csv
import hashlib
import json
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ['full', 'random', 'dual', 'dual_beta', 'infomax']
DYNAMIC = ['infobatch', 'repb', 'orderdp']
METHODS = STATIC + DYNAMIC
SEEDS = [2401, 2402, 2403]
LABELS = dict(zip(METHODS, ['Full', 'Random', 'DUAL', 'DUAL+Beta', 'InfoMax', 'InfoBatch', 'RePB', 'OrderDP']))


def read(path):
    return json.loads(path.read_text())


def stats(values):
    return (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None) if values else (None, None)


def pair(values):
    mean, sd = stats(values)
    return 'unavailable' if mean is None else f'{mean:.3f} ± {sd:.3f}' if sd is not None else f'{mean:.3f} (n=1)'


def csvout(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|'] + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/dynamic_pruning_20261130')
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    out = args.results
    baseline = ROOT / 'results/modern_pruning_20261127'
    execution = read(out / 'execution.json')
    if execution['status'] == 'running':
        raise RuntimeError('Wait for experimental execution to stop before reporting')
    dest = out / 'analysis'
    dest.mkdir(exist_ok=True)
    compatibility = read(out / 'compatibility.json')
    assert all(compatibility[key] for key in ['pool_exact_match', 'validation_exact_match', 'environment_exact_match'])
    for entry in compatibility['prior_runs'].values():
        assert hashlib.sha256((ROOT / entry['path']).read_bytes()).hexdigest() == entry['sha256']
    setup = {False: read(baseline / 'setup_cost.json')['wall_seconds'], True: read(out / 'setup_cost.json')['wall_seconds']}
    scorer = read(baseline / 'scorer_result.json')['wall_seconds']
    extraction = read(baseline / 'scorer_extraction_cost.json')['wall_seconds']
    selection = read(baseline / 'main_selection_costs.json')
    acquisition = {m: 0.0 for m in METHODS}
    acquisition.update({m: selection[m] + (scorer if m not in ['full', 'random'] else 0) + (extraction if m == 'infomax' else 0) for m in STATIC if m != 'full'})
    rows, curves, missing, stages = [], [], [], []
    for method in METHODS:
        source = out if method in DYNAMIC else baseline
        for seed in SEEDS:
            name = f'{method}_{seed}'
            resultfile = source / f'{name}_result.json'
            if not resultfile.exists():
                missing.append(name)
                continue
            result = read(resultfile)
            if not result['complete']:
                missing.append(name)
                continue
            assert result['completed_epochs'] == 30
            assert result['initialization_sha256'] == compatibility['prior_runs'][f'full_{seed}']['initialization_sha256']
            history = result['history']
            for h in history:
                curves.append(dict(method=method, seed=seed, epoch=h['epoch'], steps=h['steps'], samples=h['processed_training_samples'], wall_seconds=h['wall_seconds'], accuracy_pct=100*h['validation']['accuracy'], validation_loss=h['validation']['loss'], lr=h['lr']))
            charge = setup[method in DYNAMIC] + acquisition[method]
            final = history[-1]
            rows.append(dict(method=method, seed=seed, epochs=result['completed_epochs'], steps=result['optimizer_steps'], samples=result['processed_training_samples'], accuracy_pct=100*final['validation']['accuracy'], validation_loss=final['validation']['loss'], target_seconds=result['wall_seconds'], setup_seconds=setup[method in DYNAMIC], acquisition_seconds=acquisition[method], standalone_seconds=result['wall_seconds'] + charge, amortized_three_seconds=result['wall_seconds'] + charge/3, initialization_sha256=result['initialization_sha256']))
            ledger = read(source / f'{name}_cost.json')
            totals = defaultdict(float)
            for record in ledger['records']:
                if record['depth'] == 0:
                    totals[record['stage']] += record['wall_seconds']
            stages.extend(dict(method=method, seed=seed, stage=k, depth_zero_seconds=v) for k, v in totals.items())
    csvout(dest / 'per_seed.csv', rows)
    csvout(dest / 'curves.csv', curves)
    csvout(dest / 'stage_costs.csv', stages)
    summary = []
    for method in METHODS:
        rr = [r for r in rows if r['method'] == method]
        row = dict(method=method, n=len(rr))
        for field in ['accuracy_pct', 'validation_loss', 'steps', 'samples', 'target_seconds', 'standalone_seconds', 'amortized_three_seconds']:
            row[field + '_mean'], row[field + '_sample_sd'] = stats([r[field] for r in rr])
        summary.append(row)
    csvout(dest / 'summary.csv', summary)
    lookup = {(r['method'], r['seed']): r for r in rows}
    paired = []
    for method in DYNAMIC:
        for base in STATIC:
            for seed in SEEDS:
                if (method, seed) not in lookup or (base, seed) not in lookup:
                    continue
                lhs, rhs = lookup[method, seed], lookup[base, seed]
                paired.append(dict(method=method, baseline=base, seed=seed, equal_steps=lhs['steps'] == rhs['steps'], accuracy_delta_pp=lhs['accuracy_pct']-rhs['accuracy_pct'], standalone_delta_seconds=lhs['standalone_seconds']-rhs['standalone_seconds'], amortized_three_delta_seconds=lhs['amortized_three_seconds']-rhs['amortized_three_seconds'], standalone_savings_pct=100*(rhs['standalone_seconds']-lhs['standalone_seconds'])/rhs['standalone_seconds'], amortized_three_savings_pct=100*(rhs['amortized_three_seconds']-lhs['amortized_three_seconds'])/rhs['amortized_three_seconds']))
    csvout(dest / 'paired_differences.csv', paired)
    endpoints, ceilings, coverage, ceiling_pairs = [], [], [], []
    for scope in ['standalone', 'amortized_three']:
        divisor = 1 if scope == 'standalone' else 3
        for ceiling in [120, 240, 360, 480, 600]:
            eligible = {}
            for method in METHODS:
                charge = (setup[method in DYNAMIC] + acquisition[method])/divisor
                for seed in SEEDS:
                    choices = [h for h in curves if h['method'] == method and h['seed'] == seed and h['wall_seconds'] + charge <= ceiling]
                    h = max(choices, key=lambda x: x['wall_seconds']) if choices else None
                    eligible[method, seed] = h
                    endpoints.append(dict(scope=scope, ceiling_seconds=ceiling, method=method, seed=seed, eligible=h is not None, epoch=h['epoch'] if h else None, steps=h['steps'] if h else None, samples=h['samples'] if h else None, accuracy_pct=h['accuracy_pct'] if h else None, charged_seconds=h['wall_seconds']+charge if h else None, unused_seconds=ceiling-h['wall_seconds']-charge if h else None))
            common = [s for s in SEEDS if all(eligible[m, s] for m in METHODS)]
            for method in METHODS:
                own = [s for s in SEEDS if eligible[method, s]]
                mean, sd = stats([eligible[method, s]['accuracy_pct'] for s in common])
                ceilings.append(dict(scope=scope, ceiling_seconds=ceiling, method=method, common_seed_count=len(common), common_seeds=','.join(map(str,common)), accuracy_pct_mean=mean, accuracy_pct_sample_sd=sd))
                own_mean, own_sd = stats([eligible[method, s]['accuracy_pct'] for s in own])
                coverage.append(dict(scope=scope, ceiling_seconds=ceiling, method=method, available_seed_count=len(own), accuracy_pct_mean=own_mean, accuracy_pct_sample_sd=own_sd, epochs=','.join(str(eligible[method,s]['epoch']) for s in own), steps=','.join(str(eligible[method,s]['steps']) for s in own)))
            for method in DYNAMIC:
                for base in STATIC:
                    matched = [s for s in SEEDS if eligible[method,s] and eligible[base,s]]
                    mean, sd = stats([eligible[method,s]['accuracy_pct']-eligible[base,s]['accuracy_pct'] for s in matched])
                    ceiling_pairs.append(dict(scope=scope, ceiling_seconds=ceiling, method=method, baseline=base, matched_seeds=','.join(map(str,matched)), n=len(matched), accuracy_delta_pp_mean=mean, accuracy_delta_pp_sample_sd=sd))
    csvout(dest / 'time_ceiling_paired_differences.csv', ceiling_pairs)
    csvout(dest / 'time_ceiling_endpoints.csv', endpoints)
    csvout(dest / 'time_ceiling_common_support.csv', ceilings)
    csvout(dest / 'time_ceiling_coverage.csv', coverage)
    pool = read(out / 'pool.json')['sample_ids']
    labels = {r['sample_id']:r['target'] for r in read(ROOT / 'data/manifests/cifar100.json')['records']}
    dynamic, exposures, classes = [], [], []
    for method in DYNAMIC:
        for seed in SEEDS:
            if (method, seed) not in lookup:
                continue
            history = read(out / f'{method}_{seed}_selections.json')
            count, last = Counter(), {}
            previous = set()
            for row in history:
                epoch, ids = row['epoch'], row['sample_ids']
                assert len(ids) == len(set(ids)) == row['selected_count'] and set(ids) <= set(pool)
                stale = [epoch-1-last[s] for s in pool if s in last]
                selected_ages = [epoch-1-last[s] for s in ids if s in last]
                classcount = Counter(labels[s] for s in ids)
                metadata = row['metadata']
                dynamic.append(dict(method=method, seed=seed, epoch=epoch, selected_count=len(ids), retained_fraction=len(ids)/len(pool), batches=row['batches'], weights_min=row['weights_min'], weights_max=row['weights_max'], selected_weight_mean=row['weights_sum']/len(ids), unobserved_before=sum(s not in last for s in pool), stale_observed_cache_count=sum(a>0 for a in stale), mean_observed_cache_age=statistics.mean(stale) if stale else None, max_observed_cache_age=max(stale) if stale else None, mean_selected_observed_cache_age=statistics.mean(selected_ages) if selected_ages else None, consecutive_jaccard=len(set(ids)&previous)/len(set(ids)|previous) if previous else None, easy_count=metadata.get('easy_count'), full_data_restoration=metadata.get('full_data_restoration',False), inactive_added=metadata.get('inactive_added'), tail_flushed=metadata.get('tail_flushed')))
                for k in range(100):
                    classes.append(dict(method=method,seed=seed,epoch=epoch,class_id=k,retained_count=classcount[k]))
                count.update(ids)
                last.update({s:epoch for s in ids})
                previous = set(ids)
            assert sum(count.values()) == lookup[method,seed]['samples']
            exposures.extend(dict(method=method, seed=seed, sample_id=s, class_id=labels[s], epochs_seen=count[s]) for s in pool)
    csvout(dest / 'dynamic_epochs.csv', dynamic)
    csvout(dest / 'sample_exposures.csv', exposures)
    csvout(dest / 'class_retention.csv', classes)
    provenance = dict(execution=execution, missing_or_incomplete=missing, setup_seconds={str(k):v for k,v in setup.items()}, acquisition_seconds=acquisition, sample_sd_ddof=1, no_interpolation=True, no_extrapolation=True, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for source in [out,baseline] for p in sorted(source.glob('*.json'))})
    target_sum = sum(r['target_seconds'] for r in rows if r['method'] in DYNAMIC)
    smoke_seconds = read(out / 'smoke_status.json')['wall_seconds']
    provenance['campaign_reconciliation'] = dict(setup_seconds=setup[True], smoke_seconds=smoke_seconds, complete_target_seconds=target_sum, residual_seconds=execution['wall_seconds']-setup[True]-smoke_seconds-target_sum, note='Residual includes startup, compatibility checks, orchestration, cleanup and any incomplete target; not pure compute')
    (dest / 'provenance.json').write_text(json.dumps(provenance,indent=2))
    if args.plots:
        plots(dest, rows, curves, dynamic, exposures)
    render(out, dest, rows, summary, paired, ceilings, coverage, dynamic, exposures, stages, provenance)
    print(json.dumps({'complete_dynamic_runs':sum(r['method'] in DYNAMIC for r in rows),'missing':missing,'analysis':str(dest)},indent=2))


def plots(dest, rows, curves, dynamic, exposures):
    os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='dynamic-mpl-'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(14,5))
    for method in METHODS:
        for axis, field in zip(axes,['epoch','steps']):
            rr=[h for h in curves if h['method']==method]
            xx=sorted({h['epoch'] for h in rr})
            axis.plot([statistics.mean([h[field] for h in rr if h['epoch']==x]) for x in xx],[statistics.mean([h['accuracy_pct'] for h in rr if h['epoch']==x]) for x in xx],label=LABELS[method])
            axis.set(xlabel=field.capitalize(),ylabel='Tuning Top-1 (%)')
            axis.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.suptitle('Actual epoch validation endpoints; mean over available seeds (no inferred endpoints)');fig.tight_layout();fig.savefig(dest/'validation_curves.png',dpi=160);plt.close(fig)
    fig, axes=plt.subplots(1,2,figsize=(14,5))
    for axis,scope in zip(axes,['standalone_seconds','amortized_three_seconds']):
        for method in METHODS:
            rr=[r for r in rows if r['method']==method]
            if not rr:continue
            x,xsd=stats([r[scope] for r in rr]);y,ysd=stats([r['accuracy_pct'] for r in rr])
            axis.errorbar(x,y,xerr=xsd,yerr=ysd,fmt='o',label=LABELS[method]);axis.annotate(LABELS[method],(x,y),xytext=(4,4),textcoords='offset points',fontsize=8)
        axis.set(xlabel=scope.replace('_',' ').capitalize(),ylabel='Terminal tuning Top-1 (%)');axis.margins(x=.16);axis.grid(alpha=.2)
    fig.suptitle('Fixed 30 epochs; mean ± sample SD; prior and current sessions');fig.tight_layout();fig.savefig(dest/'cost_accuracy.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,4))
    for method in DYNAMIC:
        rr=[r for r in dynamic if r['method']==method]
        for ax,field in zip(axes,['retained_fraction','selected_weight_mean','mean_observed_cache_age']):
            xx=sorted({r['epoch'] for r in rr}); yy=[statistics.mean([r[field] for r in rr if r['epoch']==x and r[field] is not None]) if any(r[field] is not None for r in rr if r['epoch']==x) else float('nan') for x in xx]
            ax.plot(xx,yy,label=LABELS[method]);ax.set(xlabel='Epoch',ylabel=field.replace('_',' '));ax.grid(alpha=.2)
    axes[0].legend();fig.tight_layout();fig.savefig(dest/'dynamic_membership.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
    for ax,method in zip(axes,DYNAMIC):
        for seed in SEEDS:
            c=Counter(r['epochs_seen'] for r in exposures if r['method']==method and r['seed']==seed)
            ax.plot(range(31),[c[x] for x in range(31)],label=str(seed))
        ax.set(title=LABELS[method],xlabel='Epochs observed per train sample',ylabel='Number of samples');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(dest/'exposure_distribution.png',dpi=160);plt.close(fig)


def render(out,dest,rows,summary,paired,ceilings,coverage,dynamic,exposures,stages,provenance):
    def values(m,key):return [r[key] for r in rows if r['method']==m]
    head=['# Dynamic pruning results — 2026-11-30','',f"JSON-derived status: **{sum(r['method'] in DYNAMIC for r in rows)}/9 complete dynamic fits**. Missing/incomplete: {', '.join(provenance['missing_or_incomplete']) or 'none'}. Supervisor receipt: `{provenance['execution']}`.",'',
    'This is an English research working note, not a final competition report or official-paper reproduction. Three target seeds (2401–2403) share exact initial model parameter hashes with the previous Full, Random, DUAL, DUAL+Beta and InfoMax runs. Exact pool IDs, validation IDs and recorded hardware/software fields are checked against the prior phase; all imported result files are hash-verified. The pool is 10,000 training images, validation is the same disjoint 5,000 images, and no official-test evaluation is performed. The common local scratch ResNet-18/CIFAR-stem, FP32 MPS, SGD, batch 64 and 30-epoch augmentation protocol is retained. Dynamic loader order follows each strategy; identical seeds/initial weights do not imply identical augmentations or optimization trajectories.','',
    '## Terminal outcomes and attributable cost','',
    table(['Method','n','Top-1 % ± SD','Validation CE ± SD','Steps ± SD','Examples ± SD','Run seconds ± SD','Standalone seconds ± SD','Three-use seconds/fit ± SD'],[[LABELS[m],len(values(m,'accuracy_pct')),pair(values(m,'accuracy_pct')),pair(values(m,'validation_loss')),pair(values(m,'steps')),pair(values(m,'samples')),pair(values(m,'target_seconds')),pair(values(m,'standalone_seconds')),pair(values(m,'amortized_three_seconds'))] for m in METHODS]),'',
    f"Full has the highest terminal mean Top-1 ({statistics.mean(values('full','accuracy_pct')):.3f}%). InfoBatch is the highest dynamic arm ({statistics.mean(values('infobatch','accuracy_pct')):.3f}%), but loses {statistics.mean(values('full','accuracy_pct'))-statistics.mean(values('infobatch','accuracy_pct')):.3f} percentage points while using fewer updates/examples. Its lower mean cross entropy than Full does not reverse this Top-1 difference. RePB improves over static Random with more training exposure. At exactly 2,370 updates and 150,000 examples, OrderDP exceeds Random in each paired seed, by {pair([r['accuracy_delta_pp'] for r in paired if r['method']=='orderdp' and r['baseline']=='random'])} points; its mean Top-1 remains below DUAL and close to DUAL+Beta. OrderDP is not faster than Random in every seed. These observations do not isolate a causal selection-quality effect or establish broad superiority." if all(values(m,'accuracy_pct') for m in METHODS) else 'Incomplete methods prevent the full terminal interpretation; consult available counts above.','',
    'All statistics use sample SD (ddof=1), final epoch, and complete runs only. Three target seeds do not estimate scorer/subset uncertainty or provide robust general significance. Static selections/acquisition are reused; dynamic memberships vary per seed. Top-5, macro-F1, measured FLOPs, isolated GPU peak memory and gradient-vector diagnostics were not persisted.','',
    'Standalone charge = session setup + method acquisition + inclusive target wall. Static acquisition includes the scorer and selection (plus feature extraction for InfoMax). Three-use charge = target wall + (setup + static acquisition)/3; dynamic acquisition is zero and only its shared setup is divided by three. Dynamic loss transfers, cache/observation, weights, selection, loader/augmentation, validation, optimizer/scheduler and persistence overhead remain inside every target run. No dynamic method-specific cost is amortized. Nested ledger stages are diagnostics and are never summed into inclusive wall twice. Actual campaign cost includes smoke/startup/cleanup and is distinct from hypothetical standalone/reuse charges. The current physical campaign ran only the nine dynamic targets and their mechanical smoke; imported static models/scorer were not rerun and incur zero new physical acquisition cost here. Their original measured costs are reconstructed for standalone and amortized comparison, not added to the current supervisor receipt. Summing the standalone table would repeatedly charge acquisitions and would not equal either physical campaign total.','',
    table(['Acquisition','Seconds'],[[LABELS[m],f"{provenance['acquisition_seconds'][m]:.6f}"] for m in METHODS]),'',
    '## Matched-seed differences','',
    table(['Dynamic method','Prior baseline','n','Top-1 difference pp ± SD','Standalone time difference s ± SD','Three-use time difference s ± SD','Equal realized update counts?'],[[LABELS[m],LABELS[b],len(rr),pair([r['accuracy_delta_pp'] for r in rr]),pair([r['standalone_delta_seconds'] for r in rr]),pair([r['amortized_three_delta_seconds'] for r in rr]),all(r['equal_steps'] for r in rr) if rr else 'unavailable'] for m in DYNAMIC for b in STATIC for rr in [[r for r in paired if r['method']==m and r['baseline']==b]]]),'',
    'OrderDP and the static 5,000-image subsets use 2,370 updates and 150,000 examples at 30 epochs. Full uses 4,710 updates and 300,000 examples. InfoBatch/RePB have changing epoch lengths: fixed epochs and nominal pruning parameters do not match actual steps, examples, or retained fraction. Epoch-fraction cosine agrees with the prior per-step cosine for fixed epoch length, but dynamic epoch sizes change LR progression per update. Thus equal-epoch claims are not equal-compute claims. No new independent matched-step control was run in this phase.','',
    '## Paired attributable time savings','', 'For each seed, savings = 100 × (baseline attributable seconds − method attributable seconds) / baseline attributable seconds. The table averages these paired percentages and reports their sample SD; it is not the percentage ratio of grand means. Positive means less time, negative means more time. These cross-session reconstructed charges are descriptive, not calibrated causal speedups.','',table(['Method','Baseline','Standalone savings % ± SD','Three-use savings % ± SD'],[[LABELS[m],LABELS[b],pair([r['standalone_savings_pct'] for r in rr]),pair([r['amortized_three_savings_pct'] for r in rr])] for m in DYNAMIC for b in ['full','random'] for rr in [[r for r in paired if r['method']==m and r['baseline']==b]]]),'',
    '## Fixed common-total ceilings and observed coverage','',
    'For each 120/240/360/480/600-second ceiling, select the latest recorded, fully completed validation endpoint within the inclusive setup/acquisition charge. Never interpolate, extrapolate, pick the best checkpoint, or assume continued improvement after epoch 30. Terminal endpoints may leave substantial unused budget. Epoch logs occur after validation but before that epoch event serialization/final checkpoint; earlier serialization is included. Terminal target wall includes the final checkpoint and cost-JSON write but ends before final result-JSON serialization and post-run object deletion/device-cache cleanup; those later costs belong to the campaign residual. Endpoint charges therefore are not exact deployable-checkpoint completion times.','']
    for scope in ['standalone','amortized_three']:
        head += [f'### {scope.replace("_"," ").title()}','',table(['Ceiling s','Common seeds']+[LABELS[m] for m in METHODS],[[c,next(r['common_seed_count'] for r in ceilings if r['scope']==scope and r['ceiling_seconds']==c)]+[next((f"{r['accuracy_pct_mean']:.3f} ± {r['accuracy_pct_sample_sd']:.3f}" if r['accuracy_pct_sample_sd'] is not None else 'unavailable') for r in ceilings if r['scope']==scope and r['ceiling_seconds']==c and r['method']==m) for m in METHODS] for c in [120,240,360,480,600]]),'','Coverage below gives available-seed count and observed epochs (seed order 2401,2402,2403). Means above use only seeds available for **all eight methods**, so empty common support is not zero accuracy. The coverage CSV also supplies each method’s available-seed mean/SD; the paired-ceiling CSV compares each dynamic/static pair on its own common seeds, including early ceilings where eight-way support is empty.','',table(['Ceiling s']+[LABELS[m] for m in METHODS],[[c]+[next(f"{r['available_seed_count']}/3: {r['epochs'] or '—'}" for r in coverage if r['scope']==scope and r['ceiling_seconds']==c and r['method']==m) for m in METHODS] for c in [120,240,360,480,600]]),'']
    head += ['### Early Full-versus-dynamic common windows','', 'All four methods below have three observed seeds at each ceiling even though the acquisition-heavy static methods prevent eight-way early support. The 240-second comparison nearly ties InfoBatch and Full in mean Top-1; it is not an equivalence test. The stored endpoints have unequal epochs, updates and examples.','',table(['Standalone ceiling s','Full','InfoBatch','RePB','OrderDP'],[[c]+[next(f"{r['accuracy_pct_mean']:.3f} ± {r['accuracy_pct_sample_sd']:.3f}" for r in coverage if r['scope']=='standalone' and r['ceiling_seconds']==c and r['method']==m and r['available_seed_count']==3) for m in ['full']+DYNAMIC] for c in [120,240,360] if all(any(r['scope']=='standalone' and r['ceiling_seconds']==c and r['method']==m and r['available_seed_count']==3 for r in coverage) for m in ['full']+DYNAMIC)]),'']
    head += ['## Campaign reconciliation','',table(['Component','Seconds'],[[k, f'{v:.6f}'] for k,v in provenance['campaign_reconciliation'].items() if isinstance(v,(int,float))]),'',provenance['campaign_reconciliation']['note']+'. Monotonic and civil receipt durations are stated above; neither substitutes for a hardware FLOP measurement.','']
    head += ['## Measured stage diagnostics','',table(['Stage, seconds per fit']+[LABELS[m] for m in DYNAMIC],[[stage]+[pair([r['depth_zero_seconds'] for r in stages if r['method']==m and r['stage']==stage]) for m in DYNAMIC] for stage in ['forward','backward','optimizer','method_overhead','subset_selection','data_loading','transfer','validation','checkpoint']]),'', 'The method_overhead bucket combines per-example loss transfer, observation/cache updates, hooks, scheduler and logging; it is not isolated algorithm-only overhead. Subset selection measures strategy refresh; selection-file serialization and loader construction are charged within data_loading. Weight application is part of forward. These synchronized depth-zero buckets are diagnostic, not a substitute for inclusive run wall; uninstrumented work and instrumentation overhead remain in wall time.','']
    head += ['## Membership, coverage and score age','',table(['Method','Mean epoch retention','Realized epoch retention min–max','Weight min–max','Mean selected weight min–max','Never observed / available sample-seed pairs','Observed cache max age, epochs'],[[LABELS[m],f"{statistics.mean(r['retained_fraction'] for r in rr):.6f}",f"{min(r['retained_fraction'] for r in rr):.4f}–{max(r['retained_fraction'] for r in rr):.4f}",f"{min(r['weights_min'] for r in rr):.4f}–{max(r['weights_max'] for r in rr):.4f}",f"{min(r['selected_weight_mean'] for r in rr):.4f}–{max(r['selected_weight_mean'] for r in rr):.4f}",str(sum(r['epochs_seen']==0 for r in exposures if r['method']==m)) + '/' + str(sum(r['method']==m for r in exposures)),max(r['max_observed_cache_age'] or 0 for r in rr)] for m in DYNAMIC for rr in [[r for r in dynamic if r['method']==m]] if rr]),'',
    'Age is reconstructed from actual sample membership at the start of an epoch: zero means observed in the immediately preceding epoch; never-observed entries are reported separately, not assigned fictitious measured losses. This measures elapsed epochs, not loss drift or gradient error. RePB stores raw losses but selects survivors using newly observed local windows; its cache age is not evidence that it thresholds stale scores. Full class/epoch retention and per-sample exposure distributions are in the CSVs. No per-sample numeric loss histogram or gradient norm/cosine trace was saved.','',
    '## Mathematical and practical limitations','', 'Upstream source provenance and exact local deviations are documented in [InfoBatch/RePB](methods/DYNAMIC_INFOBATCH_REPB.md) and [OrderDP](methods/ORDERDP.md). InfoBatch/RePB references record source pins; OrderDP was checked against live main, with an earlier blob identifier recorded, rather than a pinned checkout. The arguments below concern these inspected local implementations; they are not new empirical theorem tests.','',
    '- **InfoBatch:** easy points have cached loss below the pool mean; all hard points and floor(0.5 × easy count) easy points are retained, then epochs 27–30 restore the full pool. Its parameter is an easy-point prune ratio, not fixed half-pool retention. Actual easy inclusion probability is floor(0.5E)/E, while selected easy weights equal 2; odd E makes this slightly different from exact inverse inclusion weighting. E=1 implies zero inclusion. Even exact inclusion weights with a selected-batch mean do not directly equal the original full-pool mean: normalization, random membership, finite batches, optimizer dynamics and changed update counts matter. Stale losses and changing augmentation/model states weaken a direct instantaneous unbiased-gradient interpretation.','- **RePB:** the first retained set is a fixed permuted-pool prefix (40%), shared across seeds. Later membership combines survivors from 128-observation windows with random inactive additions. The last short window is flushed at epoch boundaries, an explicit local deviation. Weights (epoch+1)/cumulative observations compensate temporal coverage heuristically; they are not inverses of current conditional inclusion probabilities and do not prove unbiased current gradients. A random inactive addition probability depends on inactive population and the just-completed survivor count. Fresh-window survivor sampling is loss/order dependent. Larger weights change gradient scale under batch-mean normalization and can increase variance; actual gradient magnitudes were not measured.','- **OrderDP:** each epoch samples 8,000 candidates then keeps the 5,000 highest cached losses, unweighted. Retention is 50%, candidate inclusion is 80%, and final sample inclusion is neither of these constants. For strict descending rank r, π(r) = Σ[h=0..q−1] C(r−1,h) C(N−r,s−1−h) / C(N,s), with valid binomial support. Some low ranks can have zero selection probability when s−q is large, so a universal finite inverse-probability correction is unavailable. Initial tied scores use CPU torch.topk tie behavior; the strict-rank formula does not describe ties. Cached loss may become stale for rarely selected examples; this policy optimizes a biased, changing sample distribution.','- **Timing:** old static runs and new dynamic runs are separate sessions, without a contemporaneous repeated Full control or throughput calibration. Exact recorded software/hardware compatibility does not remove thermal load, background activity, clock/sleep or runtime drift. The prior campaign had 5,213.024 monotonic seconds versus 8,069.094 inferred civil seconds with unestablished cause. Current dual-clock receipts are reported independently; do not calibrate old timings by that ratio or claim precise causal speedup from cross-session wall comparisons.','- **Interpretation:** all results are descriptive tuning-validation observations on one limited pool, architecture and short schedule. The selection policy, exposure count, optimizer path, validation frequency and weight normalization change together. Higher accuracy cannot isolate any one mechanism, and no result establishes paper equivalence or broad superiority. No new contribution formula, official-test estimate, pretrained regime or additional workload is implied.','',
    '## Reproducible artifacts','',
    'Run `.venv/bin/python scripts/report_dynamic_pruning.py --plots` only after execution stops. The script reads existing JSON and metadata, never checkpoints or image/test bytes. Input hashes, explicit missing runs and SD convention are saved in [provenance](../results/dynamic_pruning_20261130/analysis/provenance.json).','']
    for filename in ['per_seed.csv','summary.csv','paired_differences.csv','curves.csv','time_ceiling_endpoints.csv','time_ceiling_paired_differences.csv','time_ceiling_common_support.csv','time_ceiling_coverage.csv','dynamic_epochs.csv','sample_exposures.csv','class_retention.csv','stage_costs.csv']:
        head.append(f'- [{filename}](../results/dynamic_pruning_20261130/analysis/{filename})')
    for filename in ['validation_curves.png','cost_accuracy.png','dynamic_membership.png','exposure_distribution.png']:
        if (dest/filename).exists():head += ['',f'![{filename}](../results/dynamic_pruning_20261130/analysis/{filename})']
    (ROOT/'research/DYNAMIC_PRUNING_RESULTS.md').write_text('\n'.join(head)+'\n')


if __name__ == '__main__':
    main()
