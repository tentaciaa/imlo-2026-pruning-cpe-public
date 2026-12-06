"""Three omission alternatives after one shared context update, fixed CPU image transforms."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent/'targeted_controls_20261203'
sys.path[:0] = [str(ROOT), str(PREVIOUS)]
from branch_worker import read_input, state_digest
from src.data.loading import build_transforms
from src.evaluation import classification_metrics
from src.models import ModelConfig, build_model
from src.training import _cpu_tree, _restore_rng, _rng_state, load_checkpoint
from supervise import clock, record

RAW = HERE/'raw'
tick = time.perf_counter
sync = torch.mps.synchronize


def guard():
    if str(os.getppid()) != os.environ.get('PAIRED_SUPERVISOR'):
        raise RuntimeError('Supervisor required')
    if time.time() >= clock['deadline_unix']-5:
        raise TimeoutError('Deadline')


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_new(path, obj):
    # Atomically expose only complete JSON; fsync durable bytes before linking.
    tmp = path.with_suffix('.building')
    with tmp.open('w') as stream:
        json.dump(obj, stream, allow_nan=False, separators=(',', ':'))
        stream.flush()
        os.fsync(stream.fileno())
    os.link(tmp, path)
    tmp.unlink()


def snapshot(model, opt):
    sync()
    return dict(model=_cpu_tree(model.state_dict()), optimizer=_cpu_tree(opt.state_dict()), rng=_rng_state())


def fingerprints(state):
    return {key:state_digest(state[key]) for key in ('model','optimizer','rng')}


def restore(model, opt, state, expected):
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    opt.zero_grad(set_to_none=True)
    model.train()
    _restore_rng(state['rng'])
    actual = fingerprints(snapshot(model,opt))
    if actual != expected:
        raise ValueError('Restored state mismatch')
    assert all(p.dtype == torch.float32 and p.device.type=='mps' for p in model.parameters())
    return actual


def bn(model):
    return {name:buf.detach().cpu().numpy().copy() for name,buf in model.named_buffers()
            if 'running_' in name or 'num_batches_tracked' in name}


def update(did, action, ix, batch, omitted, model, opt, rows, tf):
    guard()
    record('update_reservation', decision_id=did, branch=action, index=ix)
    sync()
    start=tick()
    slots=[j for j,index in enumerate(batch) if index != omitted]
    ids=[rows[batch[j]]['sample_id'] for j in slots]
    images=torch.stack([read_input(rows[batch[j]]['filename'],tf,
                      f'paired:{did}:{ix}:{j}:{sid}') for j,sid in zip(slots,ids)])
    labels=torch.tensor([int(rows[batch[j]]['target']) for j in slots])
    data_end=tick()
    # Measure verification separately from synchronized training and image handling.
    hashes=[hashlib.sha256(x.numpy().data).hexdigest() for x in images]
    verify_end=tick()
    opt.zero_grad(set_to_none=True)
    loss=F.cross_entropy(model(images.to('mps')),labels.to('mps'),reduction='mean')
    loss.backward()
    opt.step()
    sync()
    model_end=tick()
    objective=loss.item()
    assert math.isfinite(objective)
    data_seconds=data_end-start
    model_seconds=model_end-verify_end
    return dict(slots=slots,ids=ids,augment_sha256=hashes,batch_size=len(ids),denominator=len(ids),
                learning_rates=[g['lr'] for g in opt.param_groups], mean_loss=objective,data_seconds=data_seconds,
                model_seconds=model_seconds,total_seconds=data_seconds+model_seconds,
                verification_seconds=verify_end-data_end)


def evaluate(model,valinputs,y,ids):
    sync()
    start=tick()
    model.eval()
    with torch.no_grad():
        logits=torch.cat([model(batch.to('mps')).cpu() for batch in valinputs.split(128)]).numpy()
    sync()
    assert logits.shape==(256,182)
    metrics=classification_metrics(logits,y,sample_ids=ids)
    z=logits.astype(np.float64)
    z-=z.max(axis=1,keepdims=True)
    ce=np.log(np.exp(z).sum(1))-z[np.arange(len(y)),y]
    assert abs(ce.mean()-metrics['cross_entropy'])<1e-12
    scores=dict(ce=float(ce.mean()),top1=metrics['top1_accuracy'],macro_f1=metrics['macro_f1'],
                macro_recall=metrics['macro_recall'])
    return dict(eval_seconds=tick()-start,scores=scores,y=y.tolist(),pred=logits.argmax(1).tolist(),ce=ce.tolist())


def verify(d, branches, rows, baseline_bn, bn_arrays):
    full=branches['full']['updates']
    for action,branch in branches.items():
        assert len(branch['updates'])==3
        removed=d[action[-1]] if action!='full' else None
        for ix,(u,ref) in enumerate(zip(branch['updates'],full),1):
            slots=[j for j,index in enumerate(d['batches'][ix]) if ix!=1 or index!=removed]
            assert u['slots']==slots and u['batch_size']==(127 if ix==1 and removed is not None else 128)
            assert u['ids']==[rows[d['batches'][ix][j]]['sample_id'] for j in slots]
            assert u['ids']==[ref['ids'][j] for j in slots]
            assert u['augment_sha256']==[ref['augment_sha256'][j] for j in slots]
            assert u['learning_rates']==ref['learning_rates']
        for name,initial in baseline_bn.items():
            if 'num_batches_tracked' in name:
                assert np.array_equal(bn_arrays[action+'/terminal/'+name], initial+3)
        branch['bn_difference_from_full']={}
        for when in ['action','terminal']:
            reference={k:bn_arrays['full/'+when+'/'+k] for k in baseline_bn}
            branch['bn_difference_from_full'][when]={
                kind:max(float(np.max(np.abs(bn_arrays[action+'/'+when+'/'+k]-reference[k])))
                         for k in reference if kind in k) for kind in ('running_mean','running_var')}


def run():
    guard()
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0' or not torch.backends.mps.is_available():
        raise RuntimeError('MPS required with fallback disabled')
    prereg=HERE/'ONKAYIT.md'
    allocation_path=HERE/'allocation.json'
    registration_hash=digest_file(prereg)
    allocation_hash=digest_file(allocation_path)
    allocation=json.loads(allocation_path.read_text())
    RAW.mkdir(exist_ok=True)
    setup_start=tick()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.45)
    torch.manual_seed(511)
    torch.mps.manual_seed(511)
    tf=build_transforms('iwildcam',128,training=True)
    eval_tf=build_transforms('iwildcam',128)
    with (ROOT/'results/iwildcam_pilot/pool/pool.csv').open() as f:
        rows={int(r['pool_index']):r for r in csv.DictReader(f)}
    assert len(rows)==10000 and all(r['split']=='train' for r in rows.values())
    val=json.loads((PREVIOUS/'allocation.json').read_text())['val']
    valids=[r['id'] for r in val]
    assert valids==allocation['val_ids'] and len(set(valids))==256 and all(i.startswith('iwildcam:2.0:val:') for i in valids)
    val_start=tick()
    valinputs=torch.stack([read_input(r['filename'],eval_tf) for r in val])
    y=np.array([r['label'] for r in val],dtype=np.int64)
    val_seconds=tick()-val_start
    model=build_model(ModelConfig('resnet18',182,128,511)).to('mps')
    opt=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005)
    sync()
    record('worker_setup',setup_seconds=tick()-setup_start,val_data_seconds=val_seconds,
           allocation_sha256=allocation_hash,registration_sha256=registration_hash,
           worker_sha256=digest_file(Path(__file__)),torch_version=str(torch.__version__),
           mps_available=True,cpu_fallback=False,deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    durations=[]
    for d in allocation['decisions']:
        did=d['decision_id']
        output=RAW/(did+'.json')
        if output.exists():
            raise FileExistsError(output)
        guard()
        estimate=max(60,2*max(durations,default=0)+10)
        if clock['deadline_unix']-time.time() < estimate:
            record('budget_stop_before_decision',decision_id=did,required_reserve_seconds=estimate)
            break
        start=tick()
        record('decision_start',decision_id=did,selected=d['selected'],allocation_sha256=allocation_hash)
        path=ROOT/d['checkpoint']
        assert digest_file(path)==d['checkpoint_sha256']
        ck=load_checkpoint(path,trusted=True)
        assert ck['seed']==d['seed'] and ck['step']==d['step'] and ck['model_training']
        assert 'mps' in ck['rng']
        expected=fingerprints(ck)
        actual=restore(model,opt,ck,expected)
        source_restore_seconds=tick()-start
        for label in ('A','B'):
            c=d['candidates'][label]
            assert c['id']==rows[d[label]]['sample_id'] and c['pool_index']==d[label]
            last=ck['exposure_history'][c['id']][-1]
            assert last['loss']==c['loss'] and last['step']==c['observation_step']<=d['step']
            assert d[label] not in d['batches'][0] and d['batches'][1].count(d[label])==1
        assert min(d['candidates'],key=lambda k:(d['candidates'][k]['loss'],d['candidates'][k]['id']))==d['selected']
        assert all(len(set(b))==len(b)==128 for b in d['batches']) and d['A']!=d['B']
        assert set(d['branch_order'])=={'full','omit_A','omit_B'} and len(d['branch_order'])==3
        del ck
        context=update(did,'context',0,d['batches'][0],None,model,opt,rows,tf)
        branch_start=tick()
        state=snapshot(model,opt)
        frozen=fingerprints(state)
        initial_bn=bn(model)
        snapshot_seconds=tick()-branch_start
        bn_arrays={'context/'+k:v for k,v in initial_bn.items()}
        branches={}
        for action in d['branch_order']:
            guard()
            t=tick()
            restored=restore(model,opt,state,frozen)
            restore_seconds=tick()-t
            updates=[]
            for ix,batch in enumerate(d['batches'][1:],1):
                omitted=d[action[-1]] if ix==1 and action!='full' else None
                u=update(did,action,ix,batch,omitted,model,opt,rows,tf)
                updates.append(u)
                if ix in (1,3):
                    stage='action' if ix==1 else 'terminal'
                    bn_arrays.update({action+'/'+stage+'/'+k:v for k,v in bn(model).items()})
            branches[action]=dict(updates=updates,restore_seconds=restore_seconds,restored=restored,
                                  **evaluate(model,valinputs,y,valids))
            # A partial branch can be audited after interruption; excluded until complete marker exists.
            record('branch_finished',decision_id=did,branch=action,scores=branches[action]['scores'])
        verify(d,branches,rows,initial_bn,bn_arrays)
        assert frozen==fingerprints(state)
        bnp=RAW/(did+'_bn.npz')
        np.savez_compressed(bnp,**bn_arrays)
        assert allocation_hash==digest_file(allocation_path) and registration_hash==digest_file(prereg)
        duration=tick()-start
        write_new(output,dict(decision_id=did,seed=d['seed'],step=d['step'],checkpoint=d['checkpoint'],
            selected=d['selected'],candidates=d['candidates'],allocation_sha256=allocation_hash,
            registration_sha256=registration_hash,source_sha256=d['checkpoint_sha256'],source_restored=actual,
            source_restore_seconds=source_restore_seconds,branch_snapshot_seconds=snapshot_seconds,
            branch_point_hashes=frozen,bn_npz_sha256=digest_file(bnp),context_update=context,
            val_ids=valids,physical_updates=10,scientific_horizon=4,branch_order=d['branch_order'],
            branches=branches,verified=True,decision_seconds=duration))
        duration=tick()-start
        durations.append(duration)
        record('decision_complete',decision_id=did,decision_including_write_seconds=duration,
               raw_sha256=digest_file(output))
        print('complete',did,round(duration,2),flush=True)
    record('worker_finish',completed=len(durations))


if __name__=='__main__':
    run()
