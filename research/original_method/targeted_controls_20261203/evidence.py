"""Verify the historical train pool and archive supporting experiment design. CPU metadata only."""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.data.splits import stratified_indices

def file_hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def run():
    pilot = ROOT / 'results/iwildcam_pilot'
    metadata = ROOT / 'data/iwildcam-wilds-v2/metadata.csv'
    allowed = {k: [] for k in ('train', 'val', 'id_val')}
    with metadata.open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            split = row['split']
            if split in allowed:
                allowed[split].append((f'iwildcam:2.0:{split}:{i}', int(row['y']), row['filename']))
    train = allowed['train']
    indexes = list(stratified_indices([r[1] for r in train],10000,101))
    random.Random(101).shuffle(indexes)
    records = [train[i] for i in indexes]
    ids = [r[0] for r in records]
    pool_path = pilot / 'pool/pool.json'
    pool = json.loads(pool_path.read_text())
    with (pilot/'pool/pool.csv').open() as f:
        rt = [(r['sample_id'], int(r['target']), r['filename']) for r in csv.DictReader(f)]
    assert pool['sample_ids']==ids and rt==records and len(set(ids))==len(ids)==10000
    assert (len(train),len(allowed['val']),len(allowed['id_val']))==(129809,14961,7314)
    assert set(ids).isdisjoint(r[0] for s in ('val','id_val') for r in allowed[s])
    supporting = [ROOT/'research/original_method'/f for f in ['CROSS_DATASET_GAP_REFINEMENT.md','CROSS_DATASET_CIFAR_EVIDENCE.md','CROSS_DATASET_IWILDCAM_EVIDENCE.md','FINDINGS.md']]
    supporting += [pilot/'PROTOCOL.md',pilot/'frozen_config.json',pilot/'analysis/final_metrics.csv', ROOT/'scripts/run_iwildcam_pilot.py',pool_path,pilot/'pool/pool.csv',pilot/'pool/train_near_duplicate_links.json',
                   ROOT/'results/iwildcam_hardware/compute/r128_b128_sustained.json']
    with (pilot/'analysis/final_metrics.csv').open() as f:
        costs = {r['method']: float(r['attributable_seconds']) for r in csv.DictReader(f) if r['split']=='val'}
    inventory = {d.name:{p.name:p.stat().st_size for p in d.glob('*.pt*')} for d in sorted(pilot.iterdir()) if d.is_dir() and list(d.glob('*.pt*'))}
    archive = dict(pool_count=len(ids), ordered_pool_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(), ordered_pool_file_sha256=file_hash(pool_path), split_id_hashes={s:hashlib.sha256('\n'.join(r[0] for r in rows).encode()).hexdigest() for s,rows in allowed.items()},
                   split_counts={s:len(rows) for s,rows in allowed.items()}, pilot_n_classes=len(set(r[1] for r in records)), membership_order_filename_target_agreement=True, prior_cost_seconds=costs,
                   pilot_checkpoint_inventory=inventory, evidence_hashes={str(f.relative_to(ROOT)):file_hash(f) for f in supporting})
    dest=HERE/'evidence.json'
    if dest.exists() and json.loads(dest.read_text())!=archive: raise ValueError('Evidence changed')
    dest.write_text(json.dumps(archive,indent=2)+'\n')
if __name__=='__main__': run()
