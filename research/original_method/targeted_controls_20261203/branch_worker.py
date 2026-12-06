"""Budget-supervised, four-step matched train interventions. No policy deployment."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from budget import reserve_update, write
from src.data.loading import build_transforms
from src.evaluation import classification_metrics
from src.models import ModelConfig, build_model
from src.training import _restore_rng, _rng_state, load_checkpoint
from src.utils.device import resolve_device

DATA = ROOT/'data/iwildcam-wilds-v2'
OUTPUT = HERE/'branches'
clock = time.perf_counter


def guard():
    if os.environ.get('TARGETED_PARENT') != str(os.getppid()):
        raise RuntimeError('Missing campaign supervisor')
    if time.time() >= float(os.environ['TARGETED_DEADLINE']) - 5:
        raise TimeoutError('Diagnostic deadline reached')


def state_digest(value):
    """Compare tensors, buffers, optimizer hyperparameters and RNG by content across devices."""
    h = hashlib.sha256()
    def walk(v):
        if torch.is_tensor(v):
            walk(v.detach().cpu().contiguous().numpy())
        elif isinstance(v, np.ndarray):
            h.update(f'ndarray:{v.dtype}:{v.shape}:'.encode())
            h.update(v.tobytes())
        elif isinstance(v, dict):
            h.update(b'dict')
            for k in sorted(v, key=str):
                walk(k)
                walk(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(type(v).__name__.encode())
            for x in v:
                walk(x)
        else:
            h.update(repr(v).encode()+b'\0')
    walk(value)
    return h.hexdigest()


def read_input(filename, transform, salt=None):
    with Image.open(DATA/'train'/filename) as im:
        rgb = im.convert('RGB')
    if salt is None:
        return transform(rgb)
    local_seed = int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8], 'big') % 2**32
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(local_seed)
        return transform(rgb)


def history(records, step):
    assert all(r['step']<=step for r in records)
    last = records[-1] if records else None
    prev = records[-2] if len(records)>1 else None
    return dict(count=len(records),last_step=last['step'] if last else None,
                last_loss=last['loss'] if last else None,prev_loss=prev['loss'] if prev else None,
                age_at_action=step+1-last['step'] if last else None,
                last_confidence=math.exp(-last['loss']) if last else None,
                last_prediction=last['prediction'] if last else None,
                previous_prediction=prev['prediction'] if prev else None)


def batch_ids(cell, ids, context, action):
    bg = cell['background']
    batch0 = [ids[context], *bg[:127]]
    slot0 = ids['target'] if action=='process' else ids['replacement']
    batch1 = ([slot0] if action!='omit' else []) + bg[127:254]
    return [batch0,batch1,bg[254:382],bg[382:510]]


def bn_snapshot(model, tag, snapshots):
    for name,buf in model.named_buffers():
        if 'running_' in name or 'num_batches_tracked' in name:
            snapshots[tag+'/'+name] = buf.detach().cpu().numpy().copy()


def run():
    guard()
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0':
        raise RuntimeError('MPS fallback not disabled')
    start = clock()
    device = resolve_device('mps')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.45)
    allocation = json.loads((HERE/'allocation.json').read_text())
    with (ROOT/'results/iwildcam_pilot/pool/pool.csv').open() as f:
        rows = {r['sample_id']:r for r in csv.DictReader(f)}
    assert len(rows)==10000 and all(r['split']=='train' for r in rows.values())
    matches = {m['name']:m for m in allocation['matches']}
    train_tf = build_transforms('iwildcam',128,training=True)
    eval_tf = build_transforms('iwildcam',128)
    val = allocation['val']
    if len(val)!=256 or any(not v['id'].startswith('iwildcam:2.0:val:') for v in val):
        raise ValueError('Unexpected held-out slice')
    # Only an evaluation input cache: no weights, predictions or training images are shared.
    val_inputs = torch.stack([read_input(v['filename'],eval_tf) for v in val])
    y_val = np.array([v['label'] for v in val],dtype=np.int64)
    valids = [v['id'] for v in val]
    OUTPUT.mkdir(exist_ok=True)
    write(OUTPUT/'setup.json',dict(seconds=clock()-start,unique_val=len(val),eval_cpu_cache_bytes=val_inputs.numel()*4))
    last_ck = None
    model = build_model(ModelConfig('resnet18',182,128,511)).to(device)
    optimizer = torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005)
    for cell in allocation['cells']:
        guard()
        seed,step,name = cell['seed'],cell['step'],cell['matching']
        m = matches[name]
        if (seed,step) != last_ck:
            load_start = clock()
            path = HERE/'controls'/f'seed{seed}'/'fixed'/f'checkpoint_{step}.pt'
            with path.open('rb') as f:
                file_hash = hashlib.file_digest(f,'sha256').hexdigest()
            assert file_hash == json.loads(path.with_suffix('.sha256.json').read_text())['sha256']
            ck = load_checkpoint(path,trusted=True)
            assert ck['seed']==seed and ck['step']==step and ck['model_training']
            assert ck['augmentation']['seed']==seed
            keys = ('model','optimizer','rng')
            expected = {k:state_digest(ck[k]) for k in keys}
            write(OUTPUT/f'source_{seed}_{step}.json',dict(sha256=file_hash,digests=expected,read_seconds=clock()-load_start))
            last_ck = (seed,step)
        for context,action in cell['order']:
            guard()
            tag=f'{seed}_{step}_{name}_{context}_{action}'
            artifact = OUTPUT/(tag+'.json')
            if artifact.exists():
                raise FileExistsError(artifact)
            t0 = clock()
            model.load_state_dict(ck['model'])
            optimizer.load_state_dict(ck['optimizer'])
            model.train()
            _restore_rng(ck['rng'])
            actual = dict(model=state_digest(model.state_dict()),optimizer=state_digest(optimizer.state_dict()),rng=state_digest(_rng_state()))
            if expected!=actual:
                raise ValueError(f'Failed exact starting state verification: {tag}')
            restoration = clock()-t0
            t_sig = clock()
            histories = {k:history(ck['exposure_history'].get(i,[]),step) for k,i in m['ids'].items()}
            same_sequence = (m['sequences'][context]==m['sequences']['target'])
            sig_time = clock()-t_sig
            batches = batch_ids(cell,m['ids'],context,action)
            updates=[]
            snapshots={}
            bn_snapshot(model,'initial',snapshots)
            for ix, batch in enumerate(batches):
                guard()
                reservation = reserve_update(tag=tag,local_update=ix+1)
                torch.mps.synchronize()
                t = clock()
                # Slot 0 in the action batch is truly removed for omit. Other slot keys
                # and order remain identical across contexts/actions and checkpoint stages.
                offset=1 if ix==1 and action=='omit' else 0
                images = torch.stack([read_input(rows[s]['filename'],train_tf,
                      f"{cell['aug_salt']}:{ix}:{j+offset}") for j,s in enumerate(batch)])
                labels = torch.tensor([int(rows[s]['target']) for s in batch])
                loaded = clock()
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(images.to(device)), labels.to(device), reduction='mean')
                loss.backward()
                optimizer.step()
                torch.mps.synchronize()
                end = clock()
                objective=loss.item()
                if not math.isfinite(objective):
                    raise FloatingPointError(tag)
                updates.append(dict(reservation=reservation,batch_size=len(batch),denominator=len(batch),
                                    load_seconds=loaded-t,model_seconds=end-loaded,total_seconds=end-t,
                                    mean_loss=objective,ordered_ids_sha256=state_digest(batch)))
                bn_snapshot(model,f'after_{ix+1}',snapshots)
            train_seconds=sum(u['total_seconds'] for u in updates)
            model.eval()
            eval_start=clock()
            with torch.no_grad():
                z=torch.cat([model(x.to(device)).detach().cpu() for x in val_inputs.split(128)]).numpy()
            metric=classification_metrics(z,y_val,sample_ids=valids)
            shifted=z.astype(np.float64)-z.max(1,keepdims=True)
            per_ce=np.log(np.exp(shifted).sum(1))-shifted[np.arange(len(y_val)),y_val]
            scores=dict(ce=metric['cross_entropy'],top1=metric['top1_accuracy'],
                        macro_f1=metric['macro_f1'],macro_recall=metric['macro_recall'])
            eval_seconds=clock()-eval_start
            np.savez_compressed(OUTPUT/(tag+'.npz'),y=y_val,pred=z.argmax(1),ce=per_ce,**snapshots)
            write(artifact,dict(seed=seed,step=step,matching=name,target_id=m['ids']['target'],context=context,
                   action=action,horizon=4,histories=histories,same_sequence=same_sequence,
                   restoration_hashes=actual,source_sha256=file_hash,updates=updates,scores=scores,
                   train_seconds=train_seconds,restore_seconds=restoration,signal_seconds=sig_time,
                   eval_seconds=eval_seconds,wall_seconds=clock()-t0))
        print('completed',seed,step,name,flush=True)


if __name__=='__main__':
    run()
