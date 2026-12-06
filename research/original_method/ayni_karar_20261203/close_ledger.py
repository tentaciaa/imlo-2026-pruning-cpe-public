"""Reconcile issued updates with completed raw files and split the elapsed cost without double counting."""
import collections
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def run():
    events=[json.loads(line) for line in (HERE/'cost.jsonl').read_text().splitlines()]
    assert events[-1]['event']=='supervisor_exit'
    first=events[0]
    setup=next(e for e in events if e['event']=='worker_setup')
    raw_hashes={e['decision_id']:e['raw_sha256'] for e in events if e['event']=='decision_complete'}
    phases=collections.defaultdict(float)
    phases['before_supervisor_including_setup_probes_and_registration']=first['elapsed_seconds']
    phases['validation_image_materialization']=setup['val_data_seconds']
    phases['other_shared_worker_initialization']=setup['setup_seconds']-setup['val_data_seconds']
    reservations=[(e['decision_id'],e['branch'],e['index']) for e in events if e['event']=='update_reservation']
    assert len(set(reservations))==len(reservations)
    expected=set()
    for did,expected_sha in raw_hashes.items():
        path=HERE/'raw'/(did+'.json')
        assert sha(path)==expected_sha
        d=json.loads(path.read_text())
        assert d['verified'] and sha(HERE/'raw'/(did+'_bn.npz'))==d['bn_npz_sha256']
        phases['source_checkpoint_read_hash_restoration_and_checks']+=d['source_restore_seconds']
        phases['shared_snapshot_and_hash_verification']+=d['branch_snapshot_seconds']
        jobs=[('context',0,d['context_update'])]
        for name,b in d['branches'].items():
            phases['branch_restoration_and_checks']+=b['restore_seconds']
            phases['heldout_evaluation_and_metrics']+=b['eval_seconds']
            jobs.extend((name,i,u) for i,u in enumerate(b['updates'],1))
        for name,i,u in jobs:
            expected.add((did,name,i))
            phases['train_image_loading_and_augmentation']+=u['data_seconds']
            phases['train_augmented_input_hashing']+=u['verification_seconds']
            key=['context','action','continuation','continuation'][i]
            phases[key+'_model_and_transfer_synchronized']+=u['model_seconds']
    assert expected.issubset(set(reservations))
    total=events[-1]['elapsed_seconds']
    residual=total-sum(phases.values())
    assert residual>=0
    phases['remaining_including_imports_integrity_storage_and_process_overhead']=residual
    inputs=['worker.py','supervise.py','build_allocation.py','allocation.json','ONKAYIT.md']
    external=['src/data/loading.py','src/evaluation/__init__.py','src/training/__init__.py',
              'src/models/__init__.py','research/original_method/targeted_controls_20261203/branch_worker.py',
              'research/original_method/targeted_controls_20261203/allocation.json','results/iwildcam_pilot/pool/pool.csv']
    sources={str(p.relative_to(ROOT)):sha(p) for p in [*(HERE/n for n in inputs),*(ROOT/n for n in external)]}
    out=dict(clock=json.loads((HERE/'clock.json').read_text()),end_unix=events[-1]['unix'],
        total_diagnostic_elapsed_seconds=total,remaining_authorized_seconds=1200-total,
        cumulative_complete_decisions=len(raw_hashes),reserved_updates=len(reservations),
        complete_updates=len(expected),incomplete_update_reservations=sorted(set(reservations)-expected),
        failed_worker_attempts=sum(e['event']=='supervisor_exit' and e['status']!=0 for e in events),
        nondeterministic_algorithms_allowed=not setup['deterministic_algorithms'],
        phases_seconds=dict(phases),supervised_execution_seconds=total-first['elapsed_seconds'],
        raw_hashes=raw_hashes,source_hashes=sources)
    (HERE/'cost_receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(total, len(raw_hashes),len(reservations),len(expected))


if __name__=='__main__':
    run()
