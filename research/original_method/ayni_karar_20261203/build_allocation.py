"""Freeze a label-blind, last-observed-loss-eligible schedule from training logs."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = HERE.parent / 'targeted_controls_20261203'
POOL = ROOT / 'results/iwildcam_pilot/pool/pool.csv'
STAGES = [(511, 59), (512, 177), (511, 118), (512, 59), (511, 177), (512, 118)]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rank(scope, identity):
    return hashlib.sha256(f'same-decision-v1|{scope}|{identity}'.encode()).digest()


def build():
    with POOL.open() as stream:
        rows = {r['sample_id']: r for r in csv.DictReader(stream)}
    assert len(rows) == 10000 and all(r['split'] == 'train' for r in rows.values())
    inventory = json.loads((ARCHIVE / 'verified_checkpoints.json').read_text())
    hashes = {(r['seed'], r['step']): r['sha256'] for r in inventory}
    source_hashes = {str(POOL.relative_to(ROOT)): digest(POOL)}
    histories = {}
    for seed in (511, 512):
        trace = ARCHIVE / 'controls' / f'seed{seed}' / 'fixed/batches.jsonl'
        source_hashes[str(trace.relative_to(ROOT))] = digest(trace)
        latest = {}
        with trace.open() as stream:
            for number, line in enumerate(stream, 1):
                record = json.loads(line)
                assert number == record['step']
                for identity, loss in zip(record['ids'], record['losses'], strict=True):
                    assert identity in rows and math.isfinite(loss)
                    latest[identity] = (loss, number)
                if (seed, number) in STAGES:
                    histories[seed, number] = latest.copy()
    decisions = []
    used_sequences = set()
    orderings = list(itertools.permutations(('full', 'omit_A', 'omit_B')))
    for i, (seed, step) in enumerate(STAGES * 3):
        name = f'D{i+1:02}'
        history = histories[seed, step]
        eligible = [sid for sid in history if rows[sid]['sequence_id'] not in used_sequences]
        picks = {}
        for sid in sorted(eligible, key=lambda k: (rank(name+'/candidate', k), k)):
            row = rows[sid]
            if row['sequence_id'] in used_sequences:
                continue
            label = ('A', 'B')[len(picks)]
            loss, observed = history[sid]
            picks[label] = dict(id=sid, pool_index=int(row['pool_index']), sequence_id=row['sequence_id'],
                                loss=loss, observation_step=observed)
            used_sequences.add(row['sequence_id'])
            if len(picks) == 2:
                break
        ids = [p['id'] for p in picks.values()]
        backgrounds = sorted(rows.keys() - set(ids), key=lambda k: (rank(name+'/background', k), k))[:510]
        slots = [backgrounds[:128], ids + backgrounds[128:254], backgrounds[254:382], backgrounds[382:]]
        assert [len(batch) for batch in slots] == [128]*4 and len(set(sum(slots, []))) == 512
        checkpoint = ARCHIVE / 'controls' / f'seed{seed}' / 'fixed' / f'checkpoint_{step}.pt'
        decisions.append(dict(decision_id=name, seed=seed, step=step, checkpoint=str(checkpoint.relative_to(ROOT)),
                              checkpoint_sha256=hashes[seed, step], A=picks['A']['pool_index'], B=picks['B']['pool_index'],
                              candidates=picks, selected=min(picks, key=lambda k:(picks[k]['loss'],picks[k]['id'])),
                              n_observed=len(history), n_available_before_pair=len(eligible),
                              batches=[[int(rows[k]['pool_index']) for k in batch] for batch in slots],
                              branch_order=orderings[(i%6+i//6)%6]))
    val_file = ARCHIVE / 'allocation.json'
    source_hashes[str(val_file.relative_to(ROOT))] = digest(val_file)
    val_ids = [v['id'] for v in json.loads(val_file.read_text())['val']]
    assert len(set(val_ids)) == len(val_ids) == 256 and all(k.startswith('iwildcam:2.0:val:') for k in val_ids)
    return dict(decisions=decisions, pool_count=len(rows), source_hashes=source_hashes, val_ids=val_ids)


if __name__ == '__main__':
    output = HERE / 'allocation.json'
    content = json.dumps(build(), indent=1) + '\n'
    if output.exists():
        assert output.read_text() == content, 'Refusing to overwrite frozen allocation'
    else:
        output.write_text(content)
