"""Derive explicit planning projections from completed saved hardware probes only.

No torch import, dataset access, training or checkpoint evaluation.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
SIZES = (10000, 25000, 50000, 100000, 129809)
VAL_SIZE = 14961


def measured(stage, field='seconds'):
    values = [float(r[field]) for r in stage['iterations'] if not r['warmup']]
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError('Invalid or missing measured repetitions')
    return values


def project(source, doc):
    b = doc['batch_size']
    tr = measured(doc['stages']['e2e_train'])
    va = measured(doc['stages']['e2e_val'])
    staged = measured(doc['stages']['staged_train'])
    waits = measured(doc['stages']['e2e_train'], 'loader_wait_seconds')
    startup = doc.get('loader_iterator_startup_seconds', {})
    train_start, val_start = startup.get('train', 0.), startup.get('val', 0.)
    # Staged work is resident-device; add observed loader wait, but transfer and
    # full trainer bookkeeping remain unmeasured. Never add staged to e2e.
    proxies = {
        'observed_min_scenario': (min(tr), min(va)),
        'observed_mean_scenario': (statistics.mean(tr), statistics.mean(va)),
        'observed_max_scenario': (max(tr), max(va)),
        'staged_mean_plus_observed_loader_wait': (
            max(statistics.mean(tr), statistics.mean(staged) + statistics.mean(waits)),
            statistics.mean(va)),
    }
    for n in SIZES:
        tb, vb = math.ceil(n / b), math.ceil(VAL_SIZE / b)
        for label, (t, v) in proxies.items():
            train, val = tb * t + train_start, vb * v + val_start
            wall = train + val
            yield dict(source=str(source.resolve().relative_to(ROOT) if source.resolve().is_relative_to(ROOT) else source.resolve()),
                       source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                       resolution=doc['resolution'], batch_size=b,
                       workers=doc['loader']['num_workers'], train_examples=n,
                       validation_examples=VAL_SIZE, scenario=label,
                       train_batches=tb, validation_batches=vb,
                       projected_train_epoch_seconds=train,
                       projected_validation_pass_seconds=val,
                       projected_train_plus_val_epoch_seconds=wall,
                       projected_train_plus_val_epoch_with_25pct_reserve_seconds=1.25*wall,
                       projected_3epoch_one_seed_seconds=3*1.25*wall,
                       projected_10epoch_three_seed_seconds=30*1.25*wall,
                       projected_30epoch_three_seed_seconds=90*1.25*wall,
                       observed_train_batch_sd_seconds=statistics.stdev(tr) if len(tr)>1 else None,
                       observed_val_batch_sd_seconds=statistics.stdev(va) if len(va)>1 else None,
                       measured_train_repetitions=len(tr), measured_val_repetitions=len(va))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'results/iwildcam_hardware')
    a=p.parse_args()
    sources=sorted((a.root/'compute').glob('r*_b*.json'))
    rows=[]
    included=[]
    excluded=[]
    for path in sources:
        d=json.loads(path.read_text())
        if d.get('status')!='completed' or 'e2e_val' not in d.get('stages',{}):
            excluded.append({'source':str(path.resolve()),'status':d.get('status'),'reason':'not completed or no validation stage'})
            continue
        included.append([d['resolution'],d['batch_size']])
        rows.extend(project(path,d))
    if not rows:
        raise SystemExit('No completed train+val compute probes; no projections written.')
    with (a.root/'projections.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    expected=[[r,b] for r in (96,128,160,224) for b in (16,32,64,128)]
    missing=[x for x in expected if x not in included]
    manifest=a.root/'compute'/'grid_manifest.json'
    manifest_doc=json.loads(manifest.read_text()) if manifest.exists() else {}
    assumptions=dict(grid_coverage={'expected_cases':expected,'included_cases':included,
        'missing_cases':missing,'excluded_sources':excluded,'complete':not missing,
        'status':'complete' if not missing and manifest_doc.get('status')!='running' else 'partial',
        'producer_status':manifest_doc.get('status','unavailable'),
        'manifest':str(manifest.resolve()) if manifest.exists() else None,
        'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None},
        status='extrapolated_planning_scenarios_not_measured_epochs',
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        train_sizes=SIZES, validation_size=VAL_SIZE, round_up_partial_batches=True,
        formulas={'train':'ceil(N/b)*batch_time + measured iterator startup',
                  'val':'ceil(14961/b)*batch_time + measured iterator startup',
                  'wall':'train+val; reserve scenario multiplies by1.25'},
        reserve='25% assumed planning reserve; not measured overhead, confidence interval or upper bound',
        staged_proxy='max(mean e2e_train, mean resident staged_train + mean observed loader wait); not measured staged end-to-end',
        variability='min/mean/max per-batch observed repeats, not confidence bounds or seed uncertainty',
        excludes=['setup/import/model creation','checkpoint writes/best-model clones','full trainer hooks/logging/policy and loss-host bookkeeping','separate final validation metric pass','unmeasured sustained thermal/cache drift'],
        method_scope='Full-pool cost reference only. Do not multiply by nominal pruning ratios to assert measured method cost.',
        sustained_projection_scope='Separate sustained_projections.csv joins completed sustained train mean/max with matching completed short-grid validation mean/max; fresh25% reserve; monitoring/checkpoint/full validation metrics excluded.',
        rows=len(rows))
    (a.root/'projection_assumptions.json').write_text(json.dumps(assumptions,indent=2)+'\n')
    sustained_rows=[]
    for sustained in sorted(a.root.glob('compute*/*_sustained.json')):
        sd=json.loads(sustained.read_text())
        if sd.get('status')!='completed':
            continue
        grid=a.root/'compute'/f"r{sd['resolution']}_b{sd['batch_size']}.json"
        if not grid.exists():
            continue
        gd=json.loads(grid.read_text())
        if gd.get('status')!='completed' or 'e2e_val' not in gd.get('stages',{}):
            continue
        for row in project(grid,gd):
            if row['scenario'] not in ('observed_mean_scenario','observed_max_scenario'):
                continue
            vals=measured(sd['stages']['e2e_train'])
            t=statistics.mean(vals) if row['scenario']=='observed_mean_scenario' else max(vals)
            row['scenario']=row['scenario'].replace('observed_','sustained_train_')
            row['train_source']=str(sustained.resolve())
            row['train_source_sha256']=hashlib.sha256(sustained.read_bytes()).hexdigest()
            row['projected_train_epoch_seconds']=row['train_batches']*t+sd.get('loader_iterator_startup_seconds',{}).get('train',0.)
            wall=row['projected_train_epoch_seconds']+row['projected_validation_pass_seconds']
            row['projected_train_plus_val_epoch_seconds']=wall
            row['projected_train_plus_val_epoch_with_25pct_reserve_seconds']=1.25*wall
            row['projected_3epoch_one_seed_seconds']=3*1.25*wall
            row['projected_10epoch_three_seed_seconds']=30*1.25*wall
            row['projected_30epoch_three_seed_seconds']=90*1.25*wall
            row['observed_train_batch_sd_seconds']=statistics.stdev(vals)
            row['measured_train_repetitions']=len(vals)
            sustained_rows.append(row)
    if sustained_rows:
        with (a.root/'sustained_projections.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(sustained_rows[0]));writer.writeheader();writer.writerows(sustained_rows)
    print(f'Wrote {len(rows)} grid projection rows and {len(sustained_rows)} sustained-train projection rows.')

if __name__=='__main__':
    main()
