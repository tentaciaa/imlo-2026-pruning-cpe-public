"""Stage 4 gerçek backend. Giriş noktası watchdog.py."""
import csv
import math
import os
import resource
import sys
import time

from watchdog import HERE, RAW, digest, event, load, now_elapsed, save, stamp

ROOT = HERE.parents[1]
OLD = ROOT/'research/original_method/ayni_karar_20261203'
PREV = OLD.parent/'targeted_controls_20261203'
sys.path[:0] = [str(ROOT),str(OLD),str(PREV)]
import numpy as np
import torch
from torch.nn import functional as F
from branch_worker import read_input, state_digest
from worker import evaluate
from cpe.torch_state import TorchState
from cpe.workflow import Candidate, DecisionSpec, Sample, run_decision
from src.data.loading import build_transforms
from src.models import ModelConfig, build_model
from src.training import load_checkpoint
from gate_checks import check_gate, verify_freeze

tick = time.perf_counter


def guard():
    if os.environ.get('CPE_SUPERVISOR') != str(os.getppid()) or now_elapsed(load(HERE/'budget.json')) >= 895:
        raise RuntimeError('Supervisor or budget unavailable')


def fingerprint(s, model):
    params = dict(model.named_parameters())
    bn = {k:v for k,v in s['model'].items() if 'running_' in k or 'num_batches_tracked' in k}
    modes = s.get('module_modes') or dict.fromkeys(dict(model.named_modules()), s.get('model_training'))
    return dict(model=state_digest(s['model']), parameters=state_digest({k:s['model'][k] for k in params}),
                buffers=state_digest({k:v for k,v in s['model'].items() if k not in params}), bn=state_digest(bn),
                optimizer=state_digest(s['optimizer']),rng=state_digest(s['rng']),
                rng_components={k:state_digest(v) for k,v in s['rng'].items()},modes=state_digest(modes),
                training=all(modes.values()), lr=[g['lr'] for g in s['optimizer']['param_groups']],
                scheduler=state_digest(s.get('scheduler')))


class Backend(TorchState):
    def synchronize(self):
        torch.mps.synchronize()

    def restore(self, state):
        guard()
        super().restore(state)
        actual = fingerprint(super().snapshot(),self.model)
        assert all(p.dtype == torch.float32 and p.device.type == 'mps' for p in self.model.parameters())
        assert actual == fingerprint(state,self.model) and actual['training']
        if self.restore_count == 0:
            self.source_restored = actual
        else:
            self.active = self.order[self.restore_count-1]
            assert actual == self.branch_hash
            self.branches[self.active] = dict(pre_action=actual, updates=[])
        self.restore_count += 1

    def snapshot(self):
        state = super().snapshot()
        self.branch_state = state
        self.branch_hash = fingerprint(state,self.model)
        return state

    def update(self,batch):
        guard()
        details = self.branches.get(self.active)
        event('update_reservation',run_id=self.run_id,branch=self.active,index=len(details['updates'])+1 if details else 0)
        t=tick()
        assert all(m.training for m in self.model.modules())
        ids=[s.sample_id for s in batch]
        images=torch.stack([read_input(self.rows[s.sample_id]['filename'],self.tf,s.augmentation_key) for s in batch])
        labels=torch.tensor([int(self.rows[i]['target']) for i in ids])
        data_end=tick()
        import hashlib
        hashes=[hashlib.sha256(x.numpy().data).hexdigest() for x in images]
        verify_end=tick()
        self.optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(self.model(images.to('mps')),labels.to('mps'),reduction='mean')
        loss.backward()
        self.optimizer.step()
        self.synchronize()
        objective=loss.item()
        assert math.isfinite(objective)
        rec=dict(ids=ids,targets=labels.tolist(),slots=[int(s.augmentation_key.rsplit(':iwildcam:',1)[0].rsplit(':',1)[-1]) for s in batch],
                 augment_sha256=hashes, batch_size=len(batch),denominator=len(batch),learning_rates=[g['lr'] for g in self.optimizer.param_groups],
                 mean_loss=objective,data_seconds=data_end-t,verification_seconds=verify_end-data_end,model_seconds=tick()-verify_end)
        if details is None:
            self.context_update=rec
        else:
            details['updates'].append(rec)

    def validate(self,batch):
        assert [s.sample_id for s in batch]==self.val_ids
        outcome=evaluate(self.model,self.valinputs,self.y,self.val_ids)
        assert all(not m.training for m in self.model.modules())
        assert state_digest(self.valinputs)==self.val_hash
        self.branches[self.active].update(outcome,eval_mode=True,val_pixel_sha256=self.val_hash)
        event('branch_finished',run_id=self.run_id,branch=self.active,ce=outcome['scores']['ce'])
        return outcome['scores']['ce']


def execute(b,d,order,run_id):
    guard()
    path=RAW/(run_id+'.json')
    assert not path.exists()
    start=tick()
    ckpath=ROOT/d['checkpoint']
    assert digest(ckpath)==d['checkpoint_sha256']
    ck=load_checkpoint(ckpath,trusted=True)
    assert ck['seed']==d['seed'] and ck['step']==d['step'] and ck['model_training'] and 'mps' in ck['rng']
    candidates=[]
    for side in ('A','B'):
        c=d['candidates'][side]
        assert b.by_index[d[side]]['sample_id']==c['id']
        last=ck['exposure_history'][c['id']][-1]
        assert last['loss']==c['loss'] and last['step']==c['observation_step']<=d['step']
        candidates.append(Candidate(c['id'],c['loss']))
    batches=[]
    for ix,indices in enumerate(d['batches']):
        assert len(set(indices))==len(indices)==128
        ids=[b.by_index[i]['sample_id'] for i in indices]
        batches.append(tuple(Sample(sid,f"paired:{d['decision_id']}:{ix}:{j}:{sid}") for j,sid in enumerate(ids)))
    spec=DecisionSpec(d['decision_id'],tuple(candidates),batches[0],batches[1],tuple(batches[2:]),
                      tuple(Sample(i,i) for i in b.val_ids),tuple(order))
    b.order,b.branches,b.restore_count,b.active,b.run_id=order,{},0,'context',run_id
    event('decision_start',run_id=run_id)
    result=run_decision(spec,ck,b)
    assert result['selected']==d['selected'] and result['costs']['optimizer_updates']==10
    assert fingerprint(b.branch_state,b.model)==b.branch_hash and fingerprint(ck,b.model)==b.source_restored
    assert digest(ckpath)==d['checkpoint_sha256']
    for name,branch in b.branches.items():
        removed=None if name=='full' else d['candidates'][name[-1]]['id']
        for j,(ref,u) in enumerate(zip(b.branches['full']['updates'],branch['updates'])):
            keep=[i for i,s in enumerate(ref['ids']) if j or s!=removed]
            assert u['ids']==[ref['ids'][i] for i in keep] and u['slots']==keep
            assert u['augment_sha256']==[ref['augment_sha256'][i] for i in keep]
            assert u['denominator']==len(keep) and u['learning_rates']==ref['learning_rates']
    save(path,dict(run_id=run_id,decision_id=d['decision_id'],seed=d['seed'],step=d['step'],
         checkpoint=d['checkpoint'],source_sha256=d['checkpoint_sha256'],candidates=d['candidates'],
         source_restored=b.source_restored,branch_point_hashes=b.branch_hash,context_update=b.context_update,
         val_ids=b.val_ids,val_pixel_sha256=b.val_hash,branch_order=order,branches=b.branches,result=result,
         decision_seconds=tick()-start,memory=dict(peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         mps_current_allocated_bytes=torch.mps.current_allocated_memory(),mps_driver_allocated_bytes=torch.mps.driver_allocated_memory())))
    duration=tick()-start
    event('decision_complete',run_id=run_id,decision_including_write_seconds=duration,raw_sha256=digest(path))
    return duration


def main():
    guard()
    freeze=verify_freeze()
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and torch.backends.mps.is_available()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.45)
    torch.manual_seed(511)
    torch.mps.manual_seed(511)
    model=build_model(ModelConfig('resnet18',182,128,511)).to('mps')
    opt=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005)
    b=Backend(model,opt)
    b.tf=build_transforms('iwildcam',128,training=True)
    with (ROOT/'results/iwildcam_pilot/pool/pool.csv').open() as stream:
        b.by_index={int(r['pool_index']):r for r in csv.DictReader(stream)}
    b.rows={r['sample_id']:r for r in b.by_index.values()}
    assert len(b.rows)==10000 and all(r['split']=='train' for r in b.rows.values())
    val=load(PREV/'allocation.json')['val']
    b.val_ids=[r['id'] for r in val]
    old=load(OLD/'allocation.json')
    panel=load(HERE/'panel_allocation.json')
    assert b.val_ids==old['val_ids']==panel['val_ids'] and len(set(b.val_ids))==256
    assert all(i.startswith('iwildcam:2.0:val:') for i in b.val_ids)
    tf=build_transforms('iwildcam',128)
    b.valinputs=torch.stack([read_input(r['filename'],tf) for r in val])
    b.val_hash=state_digest(b.valinputs)
    b.y=np.array([r['label'] for r in val],dtype=np.int64)
    b.synchronize()
    event('setup_complete',torch_version=str(torch.__version__),fallback=False,device='mps',
          deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    d=old['decisions'][0]
    assert d['decision_id']=='D01'
    durations=[]
    for suffix in ('first','repeat','reverse'):
        run_id='D01_'+suffix
        order=list(reversed(d['branch_order'])) if suffix=='reverse' else d['branch_order']
        if (RAW/(run_id+'.json')).exists():
            durations.append(load(RAW/(run_id+'.json'))['decision_seconds'])
        else:
            durations.append(execute(b,d,order,run_id))
    checks=check_gate()
    remaining=900-now_elapsed(load(HERE/'budget.json'))
    estimate=6*max(15,2*max(durations))+30
    assert verify_freeze()==freeze
    gate=dict(time_utc=stamp(),freeze=freeze,checks=checks,remaining_seconds=remaining,required_seconds=estimate,
              pass_technical=all(checks.values()),proceed=all(checks.values()) and remaining>=estimate)
    save(HERE/'gate.json',gate)
    event('gate_saved',proceed=gate['proceed'],sha256=digest(HERE/'gate.json'))
    if gate['proceed']:
        for d in panel['decisions']:
            assert verify_freeze()==freeze
            execute(b,d,d['branch_order'],d['decision_id'])


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        event('worker_failure',error=repr(exc))
        raise
