"""A single bounded, matched iWildCam control; no other split or training arm."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from budget import diagnostic_preparation, write
from src.data.iwildcam import IWildCamDataset
from src.data.loading import IndexedDataset, LoaderConfig, build_transforms, make_loader
from src.evaluation import classification_metrics
from src.models import build_model, ModelConfig
from src.strategies.orderdp import OrderDPStrategy
from src.training import _rng_state, save_checkpoint
from src.utils.device import environment_info, resolve_device
from scripts.iwildcam_main_worker import PairedImages


def filehash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check_supervision():
    if os.environ.get('TARGETED_PARENT') != str(os.getppid()) or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise RuntimeError('Supervised strict-MPS execution required')


def ordered_ids(ids, seed, epoch):
    return sorted(ids,key=lambda sid: hashlib.sha256(f'order:{seed}:{epoch}:{sid}'.encode()).digest())


@torch.no_grad()
def evaluate(model, device, loader, path):
    model.eval()
    logits, labels, ids = [], [], []
    for batch in loader:
        check_supervision()
        logits.append(model(batch['image'].to(device)).cpu().numpy())
        labels.append(batch['target'].numpy())
        ids.extend(batch['sample_id'])
    z, y = np.concatenate(logits), np.concatenate(labels)
    m = classification_metrics(z,y,sample_ids=ids)
    np.savez_compressed(path, sample_ids=ids, targets=y, predictions=z.argmax(1),
                        losses=np.logaddexp.reduce(z.astype('float64'),axis=1)-z[np.arange(len(y)),y])
    return m


def fit(arm, seed):
    check_supervision()
    wall_start=time.monotonic()
    directory=OUT/'controls'/f'seed{seed}'/arm
    directory.mkdir(parents=True,exist_ok=False)
    device=resolve_device('mps')
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.45)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data=ROOT/'data/iwildcam-wilds-v2'
    pool_path=ROOT/'results/iwildcam_pilot/pool/pool.json'
    ids=tuple(json.loads(pool_path.read_text())['sample_ids'])
    if filehash(pool_path)!='f8df01675b1b1c251ee6446afe0a72418d0cb4777f9e3d5e71c2ace19dadbf0c':
        raise RuntimeError('Pool hash mismatch')
    source=IWildCamDataset(data,'train')
    lookup={r.sample_id:r for r in source.records()}
    assert len(ids)==len(set(ids))==10000 and set(ids)<=lookup.keys()
    validating={}
    for split,size in [('val',14961),('id_val',7314)]:
        src=IWildCamDataset(data,split)
        assert len(src)==size
        validating[split]=make_loader(IndexedDataset(src,src.records(),transform=build_transforms('iwildcam',128)),
                                  LoaderConfig(batch_size=128,num_workers=0,shuffle=False,seed=seed))
    model=build_model(ModelConfig('resnet18',182,128,seed))
    ih=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    identity=directory.parent/'initialization.json'
    if identity.exists() and json.loads(identity.read_text())['sha256']!=ih:
        raise RuntimeError('Unpaired initialization')
    if not identity.exists(): write(identity,dict(sha256=ih,seed=seed))
    model.to(device)
    optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005)
    strategy=OrderDPStrategy(ids, .8,.9375,seed+100) if arm=='orderdp' else None
    rng=np.random.RandomState(seed+100)
    fixed=rng.choice(len(ids),7500,replace=False)
    stages=defaultdict(float)
    hist=defaultdict(list)
    epochs=[]
    step=samples=0
    write(directory/'environment.json',environment_info(device))
    with (directory/'batches.jsonl').open('x') as trace:
        for epoch in range(3):
            t=time.monotonic()
            if strategy is not None:
                members=strategy.refresh(SimpleNamespace(epoch=epoch)).sample_ids
            else:
                draw=rng.choice(len(ids),7500,replace=False) if arm=='refreshed' and epoch else fixed
                members=[ids[i] for i in draw]
            order=ordered_ids(members, seed, epoch)
            assert len(set(order))==len(order)==7500
            write(directory/f'selection_{epoch+1}.json',order)
            ds=IndexedDataset(source,[lookup[s] for s in order],transform=build_transforms('iwildcam',128,training=True))
            loader=make_loader(PairedImages(ds,seed,epoch),LoaderConfig(batch_size=128,num_workers=0,shuffle=False,seed=seed+epoch))
            stages['selection_and_loader_setup']+=time.monotonic()-t
            model.train()
            iterator=iter(loader)
            for _ in range(len(loader)):
                check_supervision()
                t=time.monotonic(); batch=next(iterator); stages['loading']+=time.monotonic()-t
                t=time.monotonic(); optimizer.zero_grad(set_to_none=True)
                z=model(batch['image'].to(device))
                raw=F.cross_entropy(z,batch['target'].to(device),reduction='none')
                loss=raw.mean()
                loss.backward()
                optimizer.step()
                torch.mps.synchronize(); stages['transfer_forward_backward_optimizer']+=time.monotonic()-t
                t=time.monotonic()
                values=raw.detach().cpu()
                losses=values.tolist()
                preds=z.detach().argmax(1).cpu().tolist()
                if not np.isfinite(losses).all(): raise FloatingPointError('Nonfinite training loss')
                sids=list(batch['sample_id'])
                if strategy: strategy.observe(SimpleNamespace(sample_ids=sids,losses=values))
                step+=1; samples+=len(sids)
                trace.write(json.dumps(dict(epoch=epoch+1,step=step,ids=sids,losses=losses,predictions=preds))+'\n')
                trace.flush()
                stages['observation_and_recording']+=time.monotonic()-t
            if arm=='fixed':
                with diagnostic_preparation(f'prepare reference {seed} checkpoint {step}'):
                    t=time.monotonic()
                    # Recover histories solely from the prefix available as of this update.
                    with (directory/'batches.jsonl').open() as f:
                        hist=defaultdict(list)
                        for line in f:
                            rec=json.loads(line)
                            for sid,ce,pred in zip(rec['ids'],rec['losses'],rec['predictions'],strict=True):
                                hist[sid].append(dict(step=rec['step'],loss=ce,prediction=pred))
                    path=directory/f'checkpoint_{step}.pt'
                    save_checkpoint(path,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                        rng=_rng_state(),step=step,seed=seed,exposure_history=dict(hist),model_training=True,
                        augmentation=dict(seed=seed,epoch_zero_based=epoch,next_epoch=epoch+1,
                            key='SHA256(seed:epoch_zero_based:sample_id); first8 big endian %2**32')))
                    write(path.with_suffix('.sha256.json'),dict(sha256=filehash(path),step=step,bytes=path.stat().st_size))
                    stages['diagnostic_preparation']+=time.monotonic()-t
            summary=dict(epoch=epoch+1,steps=step,samples=samples)
            for split,loader in validating.items():
                t=time.monotonic()
                summary[split]=evaluate(model,device,loader,directory/f'epoch_{epoch+1}_{split}.npz')
                stages[split+'_evaluation']+=time.monotonic()-t
            epochs.append(summary)
            write(directory/'curves.json',epochs)
            print(arm,seed,epoch+1,summary['val']['cross_entropy'],flush=True)
    assert step==177 and samples==22500
    write(directory/'result.json',dict(status='completed',arm=arm,seed=seed,selection_seed=seed+100,
          samples=samples,steps=step,epochs=epochs,initialization_sha256=ih,stages=dict(stages),
          elapsed_seconds=time.monotonic()-wall_start-stages['diagnostic_preparation']))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['fixed','refreshed','orderdp'])
    p.add_argument('seed',type=int,choices=[511,512])
    a=p.parse_args(); fit(a.arm,a.seed)
