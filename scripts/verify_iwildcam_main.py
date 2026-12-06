"""Independently audit the iWildCam main campaign using its saved CPU records."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / 'results/iwildcam_main'
CLASSES = 182
COUNTS = {'train': 129809, 'val': 14961, 'id_val': 7314}
ORDER = [('full',302),('random25',302),('orderdp25',302),('orderdp25',303),
         ('random25',303),('full',303),('random50',302),('orderdp50',302),
         ('orderdp50',303),('random50',303),('infobatch50',302),('infobatch50',303),
         ('repb40',303),('repb40',302)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def store(path, doc):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def cohorts():
    data = {key: {} for key in COUNTS}
    with (PROJECT/'data/iwildcam-wilds-v2/metadata.csv').open(newline='') as f:
        for i, row in enumerate(csv.DictReader(f)):
            split = row['split']
            if split in data:
                data[split][f'iwildcam:2.0:{split}:{i}'] = int(row['y'])
    require({k:len(v) for k,v in data.items()} == COUNTS, 'Official split counts differ')
    return data


def predictions(directory, event, split, truth):
    prefix = directory / 'evaluations' / f"{event['tag']}_{split}"
    reported = load(prefix.with_suffix('.json'))
    with np.load(prefix.with_suffix('.npz'), allow_pickle=False) as d:
        labels, pred = d['targets'], d['predictions']
        require(np.array_equal(d['sample_ids'], list(truth)), 'Wrong validation IDs/order')
        require(np.array_equal(labels, list(truth.values())), 'Wrong validation targets')
        require(np.all((pred >= 0) & (pred < CLASSES)), 'Invalid predicted class')
        losses = d['losses']
        require(losses.shape == labels.shape and np.isfinite(losses).all(), 'Invalid losses')
        cm = np.bincount(labels*CLASSES + pred, minlength=CLASSES**2).reshape(CLASSES, CLASSES)
        require(np.array_equal(cm, reported['confusion_matrix']), 'Confusion mismatch')
        support = cm.sum(1)
        denom = support + cm.sum(0)
        tp = np.diag(cm)
        rc = np.divide(tp, support, out=np.zeros(CLASSES), where=support>0)
        f1 = np.divide(2*tp, denom, out=np.zeros(CLASSES), where=denom>0)
        metrics = dict(top1_accuracy=tp.sum()/labels.size, macro_recall=rc.mean(),
                       macro_f1=f1.mean(), cross_entropy=losses.mean())
        for k,value in metrics.items():
            for source in (reported,event['scores'][split]):
                require(math.isclose(float(value), source[k], rel_tol=1e-7, abs_tol=1e-8),
                        f'{prefix}: {k} mismatch')
        require(np.allclose(f1,reported['per_class_f1']), 'Per-class F1 mismatch')
        require(np.allclose(rc,reported['per_class_recall']), 'Per-class recall mismatch')
    return metrics


def audit_run(directory, arm, seed, data):
    result = load(directory/'result.json')
    cfg = load(directory/'configuration.json')
    expected_ids = list(data['train'])
    random.Random(seed + 100).shuffle(expected_ids)
    expected_hash = hashlib.sha256('\n'.join(expected_ids).encode()).hexdigest()
    require(cfg['pool_sha256']==result['pool_sha256']==expected_hash, 'Pool hash mismatch')
    require(cfg['initialization_sha256']==result['initialization_sha256']==
            load(directory.parent/'paired_identity.json')['initialization_sha256'], 'Paired init mismatch')
    require(cfg['device']=='mps' and cfg['precision']=='float32' and cfg['batch_size']==128
            and cfg['resolution']==128 and cfg['seed']==seed and cfg['arm']==arm
            and cfg['selection_seed']==seed+100, 'Run config mismatch')
    train = data['train'].keys()
    n = len(train)
    if arm.startswith('random'):
        k = int(n * (.75 if arm.endswith('25') else .5))
        choice = np.random.RandomState(seed+100).choice(n, k, replace=False)
        fixed = [expected_ids[j] for j in choice]
    tr = records(directory/'processed_batches.jsonl')
    samples = steps = 0
    boundaries = {}
    ranges = []
    for ep in range(1, 11):
        sel = load(directory/f'epoch_{ep}_selection.json')
        sids = sel['sample_ids']
        sset = set(sids)
        require(len(sset)==len(sids)==sel['count'] and sset <= train, 'Selection integrity')
        if arm=='full' or arm=='infobatch50' and ep in (1,9,10):
            require(len(sset)==n,'Full data exposure mismatch')
        if arm.startswith('random'):
            require(sids==fixed,'Random membership mismatch')
        if arm.startswith('orderdp'):
            require(len(sids)==(97356 if arm.endswith('25') else 64904),'OrderDP count')
        if arm=='repb40' and ep==1:
            require(sset==set(expected_ids[:77885]), 'RePB initial membership')
        weights = sel['weights']
        by_id = {} if weights is None else dict(zip(sids, weights, strict=True))
        remaining = len(sids)
        begin_steps, begin_samples = steps, samples
        while remaining:
            rec = next(tr)
            bids = rec['sample_ids']
            steps += 1
            samples += len(bids)
            require(rec['step']==steps and rec['epoch']==ep and len(bids)==min(128,remaining),
                    'Batch counter/order mismatch')
            require(len(set(bids))==len(bids) and set(bids)<=sset, 'Repeated/missing selected ID')
            sset.difference_update(bids)
            loss = np.array(rec['losses'])
            ws = np.array([by_id[s] for s in bids]) if by_id else np.ones(len(bids))
            require(loss.size==len(bids) and np.isfinite(rec['grad_norm']), 'Batch diagnostics')
            require(math.isclose((loss*ws).mean(),rec['mean_loss'],rel_tol=3e-5,abs_tol=2e-6),
                    'Batch objective vs losses/weights mismatch')
            remaining -= len(bids)
        require(not sset, 'Unobserved selected members')
        ranges.append(dict(epoch=ep,steps=steps-begin_steps,samples=samples-begin_samples))
        boundaries[ep]=(samples,steps)
    require(next(tr,None) is None, 'Unexpected extra updates')
    require(result['samples']==samples and result['steps']==steps and result['epoch']==10
            and result['status']=='completed','Final state mismatch')
    events = list(records(directory/'events.jsonl'))
    tags = [e['tag'] for e in events]
    required = {'sample_49152',*(f'epoch_{i}' for i in range(1,11))}
    if result['wall_seconds'] >= 1800:
        required.add('time_30m')
    require(len(set(tags))==len(tags) and required.issubset(tags),'Checkpoint tag integrity')
    require(all(x['available_seconds']<=y['available_seconds'] for x,y in zip(events, events[1:])),
            'Nonmonotonic validation availability')
    for event in events:
        tag = event['tag']
        if tag.startswith('epoch_'):
            require((event['samples'],event['steps'])==boundaries[int(tag[6:])], 'Epoch checkpoint')
        elif tag=='sample_49152':
            require((event['samples'],event['steps'])==(49152,384), 'Matched sample checkpoint')
        else:
            require(tag=='time_30m' and event['available_seconds']>=1740, 'Time checkpoint')
        for split in ('val','id_val'):
            predictions(directory,event,split,data[split])
    require(result['wall_seconds']>=events[-1]['available_seconds'], 'End wall before validation')
    ck = directory / result['checkpoint']
    require(ck.is_file() and ck.stat().st_size>1024,'Missing final checkpoint')
    return dict(status='passed',arm=arm,seed=seed,samples=samples,updates=steps,
                epoch_counts=ranges,validation_pairs=len(events),checkpoint_sha256=sha(ck),
                final_metrics=next(e for e in events if e['tag']=='epoch_10')['scores'],
                wall_seconds=result['wall_seconds'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch',action='store_true',help='Audit each completed arm once until the supervisor stops')
    p.add_argument('--arm')
    p.add_argument('--seed',type=int)
    args = p.parse_args()
    require(bool(args.arm)==bool(args.seed),'Pass --arm and --seed together')
    try:
        os.nice(10)
    except PermissionError:
        pass
    verify = ROOT/'verification'
    verify.mkdir(exist_ok=True)
    cfg = load(ROOT/'frozen_config.json')
    require([(r['arm'],r['seed']) for r in cfg['runs']]==ORDER,'Campaign order changed')
    for name, checksum in load(ROOT/'source_hashes.json').items():
        require(sha(PROJECT/name)==checksum, f'Source drift: {name}')
    budget = load(ROOT/'budget.json')
    require(budget['deadline_unix']-budget['start_unix']==budget['cap_seconds']==86400, 'Wall budget')
    data = cohorts()
    inspected = set()
    while True:
        for arm,seed in ORDER:
            if args.arm and (args.arm,args.seed)!=(arm,seed):
                continue
            if (arm,seed) in inspected:
                continue
            run = ROOT / f'seed{seed}' / arm
            if (run/'result.json').exists() and load(run/'result.json').get('status')=='completed':
                doc = audit_run(run,arm,seed,data)
                store(verify/f'{arm}_{seed}.json',doc)
                inspected.add((arm,seed))
                print(f'Audited {arm} {seed}: {doc["samples"]} observations, {doc["updates"]} steps',flush=True)
        status = load(ROOT/'campaign_status.json')['status']
        if not args.watch or status not in ('running','starting','between_arms','stopping') or time.time()>=budget['deadline_unix']:
            break
        time.sleep(30)
    receipt = dict(checked=sorted(inspected), campaign_status=status,
                   available_complete_pairs_checked=len(inspected), expected_runs=14,
                   all_runs_checked=len(inspected)==14, asof_unix=time.time())
    if args.watch:
        store(verify/'observed_campaign_audit.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__ == '__main__':
    main()
