"""Stage 4 backend adapter; captures validation IDs and CE in the original pass."""
from budget_guard import HERE, ROOT, elapsed, event, guard, read, reserve, sha, write
import csv
import os
import platform
import resource
import sys
import time

guard()
S4 = ROOT/'research/cpe_stage4_20261204'
sys.path.insert(0, str(S4))
import run_backend as s
from compare_pair import compare, audit_arm, inputs
s.guard, s.event = guard, event
tick = time.perf_counter
class Backend(s.Backend):
    def restore(self, state):
        super().restore(state)
        self.calls.append(['restore', self.active, 0])

    def update(self, batch):
        super().update(batch)
        self.calls.append(['update', self.active, len(batch)])

    def validate(self, batch):
        ids = [v.sample_id for v in batch]
        ce = super().validate(batch)
        self.branches[self.active]['validation_ids'] = ids
        self.calls.append(['validate', self.active, len(ids)])
        return ce

def setup():
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and s.torch.backends.mps.is_available()
    s.torch.set_num_threads(4)
    s.torch.set_num_interop_threads(1)
    s.torch.mps.set_per_process_memory_fraction(.45)
    s.torch.manual_seed(511)
    s.torch.mps.manual_seed(511)
    model=s.build_model(s.ModelConfig('resnet18',182,128,511)).to('mps')
    b=Backend(model,s.torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005))
    b.tf=s.build_transforms('iwildcam',128,training=True)
    with (ROOT/'results/iwildcam_pilot/pool/pool.csv').open() as stream:
        b.by_index={int(r['pool_index']):r for r in csv.DictReader(stream)}
    b.rows={r['sample_id']:r for r in b.by_index.values()}
    assert len(b.rows)==10000 and all(r['split']=='train' for r in b.rows.values())
    val=read(s.PREV/'allocation.json')['val']
    b.val_ids=[r['id'] for r in val]
    old,panel=read(s.OLD/'allocation.json'),read(S4/'panel_allocation.json')
    assert old['val_ids']==panel['val_ids']==b.val_ids and len(set(b.val_ids))==256
    assert all(i.startswith('iwildcam:2.0:val:') for i in b.val_ids)
    tf=s.build_transforms('iwildcam',128)
    b.valinputs=s.torch.stack([s.read_input(r['filename'],tf) for r in val])
    b.val_hash=s.state_digest(b.valinputs)
    b.y=s.np.array([r['label'] for r in val],dtype=s.np.int64)
    b.synchronize()
    return b,{d['decision_id']:d for d in old['decisions']+panel['decisions']}

def arm(b,d,plan,key,h=2):
    guard()
    reserve(45, key)
    path=HERE/'raw'/(key+'.json')
    assert not path.exists()
    order=d['branch_order']
    b.order=[n for n in order if plan=='F' or n!='full']
    b.calls,b.branches,b.restore_count,b.active,b.run_id=[],{},0,'context',key
    event('begin_arm',key=key)
    start=tick()
    ckpath=ROOT/d['checkpoint']
    assert sha(ckpath)==d['checkpoint_sha256']
    ck=s.load_checkpoint(ckpath,trusted=True)
    assert ck['seed']==d['seed'] and ck['step']==d['step'] and ck['model_training'] and 'mps' in ck['rng']
    candidates=[]
    for side in ('A','B'):
        c=d['candidates'][side]
        last=ck['exposure_history'][c['id']][-1]
        assert b.by_index[d[side]]['sample_id']==c['id'] and last['loss']==c['loss'] and last['step']==c['observation_step']<=d['step']
        candidates.append(s.Candidate(c['id'],c['loss']))
    batches=[]
    for ix,indices in enumerate(d['batches'][:2+h]):
        assert len(set(indices))==len(indices)==128
        ids=[b.by_index[i]['sample_id'] for i in indices]
        batches.append(tuple(s.Sample(i,f"paired:{d['decision_id']}:{ix}:{j}:{i}") for j,i in enumerate(ids)))
    spec=s.DecisionSpec(d['decision_id'],tuple(candidates),batches[0],batches[1],tuple(batches[2:]),
                        tuple(s.Sample(i,i) for i in b.val_ids),tuple(order))
    request=('L_full','G_rule') if plan=='F' else ('G_rule',)
    result=s.run_decision(spec,ck,b,metrics=request)
    b.synchronize()
    assert s.fingerprint(b.branch_state,b.model)==b.branch_hash and s.fingerprint(ck,b.model)==b.source_restored
    assert sha(ckpath)==d['checkpoint_sha256']
    for name,branch in b.branches.items():
        removed=None if name=='full' else d['candidates'][name[-1]]['id']
        for j,(batch,u) in enumerate(zip(batches[1:],branch['updates'],strict=True)):
            keep=[i for i,v in enumerate(batch) if j or v.sample_id!=removed]
            assert u['ids']==[batch[i].sample_id for i in keep] and u['slots']==keep
    memory=dict(peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                mps_current_allocated_bytes=s.torch.mps.current_allocated_memory(),
                mps_driver_allocated_bytes=s.torch.mps.driver_allocated_memory())
    write(path,dict(key=key,decision=d['decision_id'],seed=d['seed'],step=d['step'],h=h,
        checkpoint=d['checkpoint'],val_ids=b.val_ids,val_y=b.y.tolist(),memory=memory,source_sha256=d['checkpoint_sha256'],selected=d['selected'],order=order,
        candidates=d['candidates'],source=b.source_restored,branch_point=b.branch_hash,
        context=b.context_update,pixels=b.val_hash,branches=b.branches,calls=b.calls,result=result))
    duration=tick()-start
    event('end_arm',key=key,inclusive_seconds=duration,sha256=sha(path))
    return path,duration

def main():
    manifest=read(HERE.parent/'manifest.json')
    b,decisions=setup()
    event('setup_complete',torch=str(s.torch.__version__), platform=platform.platform(),machine=platform.machine(),
          device='mps',precision='float32',fallback=False,threads=s.torch.get_num_threads(),
          deterministic=s.torch.are_deterministic_algorithms_enabled())
    pairs=[]
    for entry in manifest['pairs']:
        n,did,order=entry['pair'],entry['decision'],entry['order']
        reserve(90, f'pair_{n}')
        paths,times={},{}
        for plan in order:
            paths[plan],times[plan]=arm(b,decisions[did],plan,f'{n:02d}_{did}_{plan}')
            status=audit_arm(read(paths[plan]),plan,2)
            if not all(status.values()):
                event('arm_gate_failure',key=paths[plan].stem,checks=status)
                raise ValueError('arm integrity mismatch')
        checks=compare(read(paths['F']),read(paths['R']))
        pairs.append(dict(pair=n,decision=did,order=order,times=times,
            raw={p:str(path.relative_to(HERE)) for p,path in paths.items()},
            saving_percent=100*(times['F']-times['R'])/times['F'],**checks))
        write(HERE/'pairs.json',pairs)
        if not checks['passed']:
            raise ValueError('failed equivalence; stop')
    assert len(pairs)==24
    horizons=[]
    for did in manifest['horizon_decisions']:
        if 1800-elapsed()<180:
            event('horizon_budget_stop',decision=did)
            break
        row=next(p for p in pairs if p['decision']==did)
        primary=read(HERE/row['raw']['R'])
        for h in (0,1):
            path,seconds=arm(b,decisions[did],'R',f"{row['pair']:02d}_{did}_R_h{h}",h)
            rec=read(path)
            checks=audit_arm(rec,'R',h)
            for k in ('source_sha256','source','branch_point','pixels','candidates','selected','order','val_ids','val_y'):
                checks['matched_'+k]=rec[k]==primary[k]
            checks['matched_context']=inputs(rec['context'])==inputs(primary['context'])
            for n,br in rec['branches'].items():
                checks[n+'_prefix']=[inputs(u) for u in br['updates']]==[inputs(u) for u in primary['branches'][n]['updates'][:h+1]]
            horizons.append(dict(decision=did,h=h,seconds=seconds,raw=str(path.relative_to(HERE)),
                                 primary_raw=row['raw']['R'],checks=checks,passed=all(checks.values())))
            write(HERE/'horizons.json',horizons)
            if not all(checks.values()):
                raise ValueError('horizon integrity mismatch')
if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        event('failure',error=repr(exc))
        raise
