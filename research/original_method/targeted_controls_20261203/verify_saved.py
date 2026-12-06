"""Independent CPU-only consistency checks on committed control/diagnostic records."""
import hashlib
import json
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
def get(p):return json.loads(p.read_text())
def sha(x): return hashlib.sha256(x).hexdigest()
def fhash(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def list_digest(arr):
    h=hashlib.sha256(b'list')
    for x in arr:h.update(repr(x).encode()+b'\0')
    return h.hexdigest()
def run():
    out=HERE/'analysis';out.mkdir(exist_ok=True)
    alloc=get(HERE/'allocation.json'); matches={m['name']:m for m in alloc['matches']}; sources={}; refs={}
    allowed={s:{} for s in ('train','val','id_val')}
    with (ROOT/'data/iwildcam-wilds-v2/metadata.csv').open() as f:
        for i,r in enumerate(csv.DictReader(f)):
            sp=r['split']
            if sp in allowed: allowed[sp][f'iwildcam:2.0:{sp}:{i}']=int(r['y'])
    for v in alloc['val']: assert allowed['val'][v['id']]==v['label']
    roles={x for m in matches.values() for x in m['ids'].values()}
    dc={}; counters=defaultdict(int); valids=[]
    for s in (511,512):
        for arm in ('fixed','refreshed','orderdp'):
            d=HERE/'controls'/f'seed{s}'/arm
            if (d/'result.json').exists():
                for p in sorted(d.glob('epoch_*_*.npz')):
                    sp='id_val' if p.name.endswith('id_val.npz') else 'val'
                    with np.load(p) as f:
                        ids=f['sample_ids'].tolist();ys=f['targets'].tolist()
                    assert ids==list(allowed[sp]) and all(allowed[sp][k]==v for k,v in zip(ids,ys,strict=True))
                    counters['verified_full_validation_predictions']+=len(ys)
        d=HERE/'controls'/f'seed{s}'/'fixed'
        if not (d/'result.json').exists():continue
        traces=defaultdict(list)
        for line in (d/'batches.jsonl').read_text().splitlines():
            row=json.loads(line)
            for i,l,p in zip(row['ids'],row['losses'],row['predictions'],strict=True):
                if i in roles:traces[i].append((row['step'],l,p))
        refs[s]=traces
        for t in (59,118,177):
            p=d/f'checkpoint_{t}.pt'; sk=d/f'checkpoint_{t}.sha256.json'
            assert get(sk)['sha256']==fhash(p)
            sources[s,t]=get(sk)['sha256']
    for c in alloc['cells']:
        s,t,g=c['seed'],c['step'],c['matching']; bg=c['background']; m=matches[g]
        assert len(set(bg))==len(bg)==510 and not set(bg)&roles and set(bg)<=allowed['train'].keys()
        for ctx,ac in c['order']:
            tag=f'{s}_{t}_{g}_{ctx}_{ac}'; p=HERE/'branches'/(tag+'.json')
            if not p.exists():continue
            b=get(p);assert b['target_id']==m['ids']['target'] and b['source_sha256']==sources[s,t]
            assert b['restoration_hashes']==get(HERE/'branches'/f'source_{s}_{t}.json')['digests']
            batches=[[m['ids'][ctx]]+bg[:127],
              ([] if ac=='omit' else [m['ids']['target' if ac=='process' else 'replacement']])+bg[127:254],bg[254:382],bg[382:]]
            for u,bb in zip(b['updates'],batches,strict=True):
                assert u['ordered_ids_sha256']==list_digest(bb) and u['batch_size']==u['denominator']==len(bb)
            for role,i in m['ids'].items():
                rows=[r for r in refs[s][i] if r[0]<=t]; h=b['histories'][role]
                assert h['count']==len(rows) and h['last_step']==rows[-1][0] and h['age_at_action']==t+1-rows[-1][0]
                assert abs(h['last_loss']-rows[-1][1])<1e-7 and h['last_prediction']==rows[-1][2]
                assert h['prev_loss']==(rows[-2][1] if len(rows)>1 else None)
            with np.load(p.with_suffix('.npz')) as npz:
                nkeys=[k for k in npz.files if k.startswith('initial/') and k.endswith('num_batches_tracked')]
                assert len(nkeys)>0
                for k in nkeys:
                    v0=npz[k].item(); end=k.split('/',1)[1]
                    for step in range(1,5):assert npz[f'after_{step}/{end}'].item()==v0+step
                running=[k for k in npz.files if k.startswith('initial/') and k.endswith('running_mean')]
                # Within a cell and context, the context update precedes action; compare BN states across actions.
                key=(s,t,g,ctx)
                snapshot=[npz['after_1/'+k.split('/',1)[1]] for k in running]
                if key in dc:
                    assert all(np.allclose(a,b,atol=2e-5,rtol=2e-5) for a,b in zip(snapshot,dc[key],strict=True))
                else: dc[key]=snapshot
            counters['verified_branch_states_and_slot_lists']+=1;counters['verified_branch_predictions']+=len(alloc['val'])
    v=HERE/'branch_updates.jsonl'
    if v.exists():
        reservations=[json.loads(x) for x in v.read_text().splitlines()]
        assert [r['reservation'] for r in reservations]==list(range(1,len(reservations)+1)) and len(reservations)<=320
        counters['reserved_updates']=len(reservations)
    for fn in ('frozen_control_sources.json','frozen_diagnostic_source.json'):
        if (HERE/fn).exists():
            for path,h in get(HERE/fn).items():
                file=ROOT/path if (ROOT/path).exists() else HERE/path
                assert fhash(file)==h
    counters['frozen_control_checkpoints']=len(sources)
    (out/'slot_history_verification.json').write_text(json.dumps(dict(counters),indent=2)+'\n')
    print(dict(counters))
if __name__=='__main__':run()
