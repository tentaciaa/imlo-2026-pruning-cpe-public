"""Nine frozen scientific runs, one supervised two-hour MPS budget; no test access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import fcntl
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'results/iwildcam_pilot'
RUNS = [dict(name='full', method='full'),
        dict(name='random25', method='random', prune_ratio=.25),
        dict(name='random50', method='random', prune_ratio=.5),
        dict(name='infobatch25', method='infobatch', prune_ratio=.25),
        dict(name='infobatch50', method='infobatch', prune_ratio=.5),
        dict(name='repb40', method='repb', prune_ratio=.4),
        dict(name='repb60', method='repb', prune_ratio=.6),
        dict(name='orderdp25', method='orderdp', random_len_ratio=.8, top_q_ratio=.9375),
        dict(name='orderdp50', method='orderdp', random_len_ratio=.8, top_q_ratio=.625)]
COMMON = dict(architecture='resnet18', stem='standard ImageNet', num_classes=182,
              initialization='scratch', resolution=128, batch_size=128, precision='float32',
              device='mps', epochs=3, initialization_seed=301, training_seed=301, selection_seed=401,
              optimizer='SGD', learning_rate=.1, momentum=.9, weight_decay=.0005,
              scheduler='none', workers=0, cpu_threads=4, pin_memory=False, drop_last=False,
              augmentation='original RGB -> RandomResizedCrop(128) -> RandomHorizontalFlip -> ToTensor -> ImageNet normalization',
              paired_augmentation='seed = SHA256(301:epoch:sample_id) first 8 bytes modulo 2**32; isolated CPU RNG',
              validation='entire official val and id_val after every epoch',
              primary_checkpoint='final epoch; best OOD cross entropy retained as diagnostic only',
              budget_seconds=7200, cooperative_reserve_seconds=30,
              mps_memory_fraction=.45, official_test_access=False,
              infobatch_delta=.875, repb_window_size=128,
              comparison='fixed epochs, not equal updates or matched compute')

def write(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)); temp.replace(path)

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    pool=OUT/'pool/pool.json'
    ids=json.loads(pool.read_text())['sample_ids']
    assert len(ids)==10000 and len(set(ids))==10000
    config=dict(common=COMMON,runs=RUNS,pool_sha256=digest(pool))
    p=OUT/'frozen_config.json'
    if p.exists():
        assert json.loads(p.read_text())==config, 'Frozen configuration mismatch'
    else: write(p,config)
    protocol='''# iWildCam three-epoch scientific pilot\n\nFrozen before execution. Nine runs share the same ordered train-only 10,000-image pool, standard-stem scratch ResNet18 with 182 unchanged official labels, FP32 MPS, resolution 128, batch size 128, three epochs, initialization/training seed 301 and selection seed 401. SGD learning rate 0.1, momentum 0.9, weight decay 0.0005; no scheduler, matching repository iWildCam configurations. No early stopping. No warmup, extra scoring training, or additional runs.\n\nRun order: Full; Random pruning 25%, 50%; InfoBatch easy-example pruning 0.25, 0.50; RePB parameter 0.40, 0.60; OrderDP candidate ratio 0.8 times top-q ratio 0.9375, 0.625. Random subsets are fixed across epochs with 7,500 and 5,000 examples. Existing academic strategy implementations are reused unchanged. InfoBatch restores full data at zero-based epoch floor(0.875*3)=2 and initially retains all data because scores tie. RePB uses its existing ordered-prefix initialization, fixed 128-observation windows and tail flushing. OrderDP retains exactly 7,500/5,000 per epoch with cached losses, no calibration pass, and existing CPU top-k tie behavior. Dynamic parameters are not claimed to be achieved whole-pool pruning.\n\nOriginal-resolution RGB images use repository RandomResizedCrop(128), horizontal flip and ImageNet normalization. CPU augmentation is deterministically keyed to sample ID and epoch, providing identical augmentation for shared examples in paired runs. All model initializations are SHA256 checked. Zero loader workers, four CPU threads; drop_last=False; validation images use deterministic square resize. No test or id_test images/labels are accessed.\n\nFull official val (OOD) and id_val (ID) are evaluated every epoch; all 182-output and observed-union macro metrics, confusion matrices, class support, precision, recall, F1 and accuracy are stored. Final epoch is primary. Best OOD cross-entropy checkpoint is diagnostic only. This single-seed, three-epoch exploratory pilot supports feasibility and indicative comparisons, not convergence or significance claims.\n\nOrdered processed training IDs and raw losses are written per batch; per-epoch selected IDs, weights and policy metadata are retained. Checkpoints include optimizer, RNG and strategy state. Counts include actual optimizer updates and forward/backward sample counts. Synchronized ledger separates loading, transfer, forward, backward, optimizer, subset selection, method overhead, validation, metrics and checkpoints. Total run wall time includes initialization and output; startup and common preparation are separately recorded. Nested ledger stages are diagnostic and must not be summed as independent total costs. No unvalidated FLOP estimates.\n\nA single durable supervisor starts the cumulative 7,200-second wall/MPS experiment budget at invocation, including imports, startup and all nine sequential runs. Cooperative stop reserves 30 seconds for checkpoint/results; supervisor terminates at the hard deadline. Existing outputs cannot be overwritten or automatically resumed/repeated. Partial results remain explicit. OS file cache and thermal/order effects are uncontrolled and reported.\n'''
    pp=OUT/'PROTOCOL.md'
    if pp.exists(): assert pp.read_text()==protocol
    else: pp.write_text(protocol)
    files=[Path(__file__),ROOT/'src/training/__init__.py',ROOT/'src/data/loading.py',ROOT/'src/models/__init__.py',*[ROOT/f'src/strategies/{m}.py' for m in ('infobatch','repb','orderdp')]]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    hp=OUT/'source_hashes.json'
    if hp.exists(): assert json.loads(hp.read_text())==hashes
    else: write(hp,hashes)
    print('FROZEN',flush=True)

def supervise():
    freeze()
    lock=(OUT/'execution.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    bp=OUT/'execution_budget.json'
    prior=None
    if bp.exists():
        prior=json.loads(bp.read_text())
        if prior['status']!='failed_or_stopped' or any((OUT/c['name']).exists() for c in RUNS):
            raise RuntimeError('No retry after any scientific run has begun')
        (OUT/'execution_budget_startup_failure.json').write_text(bp.read_text())
        (OUT/'execution.log').rename(OUT/'execution_startup_failure.log')
    start=time.monotonic()
    original_start=time.time() if prior is None else prior['start_unix']
    deadline=start+max(0,7200-(time.time()-original_start))
    receipt=dict(start_unix=original_start,cap_seconds=7200,status='running',wall_seconds=7200,prior_startup_failure=prior)
    write(bp,receipt)
    env=dict(os.environ,PYTORCH_ENABLE_MPS_FALLBACK='0',PYTHONHASHSEED='301',PILOT_DEADLINE=str(deadline),PILOT_PARENT=str(os.getpid()))
    with (OUT/'execution.log').open('x') as log:
        proc=subprocess.Popen([sys.executable,__file__,'--worker'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try: proc.wait(timeout=max(.01,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(proc.pid,signal.SIGKILL); proc.wait(); receipt['hard_killed']=True
    receipt.update(wall_seconds=time.time()-original_start,returncode=proc.returncode,status='finished' if proc.returncode==0 else 'failed_or_stopped')
    write(bp,receipt); print(json.dumps(receipt),flush=True)
    return proc.returncode

class PairedDataset:
    def __init__(self,base,epoch): self.base,self.epoch=base,epoch
    def __len__(self): return len(self.base)
    def __getitem__(self,i):
        import torch
        sid=self.base.records[self.base.indices[i]].sample_id
        seed=int.from_bytes(hashlib.sha256(f'301:{self.epoch}:{sid}'.encode()).digest()[:8],'big')%2**32
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return self.base[i]

def worker():
    if os.environ.get('PILOT_PARENT')!=str(os.getppid()): raise RuntimeError('Supervisor required')
    started=time.monotonic(); deadline=float(os.environ['PILOT_DEADLINE'])-30
    import random
    import numpy as np
    import torch
    from dataclasses import asdict
    from src.models import build_model,ModelConfig
    from src.data.iwildcam import IWildCamDataset
    from src.data.loading import IndexedDataset,build_transforms,make_loader,LoaderConfig
    from src.training import Trainer,TrainingConfig,ObservationRequest,_BudgetReached
    from src.strategies import StaticStrategy
    from src.strategies.infobatch import InfoBatchStrategy
    from src.strategies.repb import RePBStrategy
    from src.strategies.orderdp import OrderDPStrategy
    from src.selectors import SelectionResult
    from src.compute import CostLedger,memory_snapshot
    from src.evaluation import classification_metrics
    from src.utils.device import resolve_device,environment_info
    device=resolve_device('mps'); torch.set_num_threads(4); torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.45)
    def guard(): return 'shared_7200_second_budget' if time.monotonic()>=deadline else None
    pool=json.loads((OUT/'pool/pool.json').read_text()); pool_ids=tuple(pool['sample_ids'])
    source=IWildCamDataset(ROOT/'data/iwildcam-wilds-v2','train')
    lookup={r.sample_id:r for r in source.records()}; records=[lookup[s] for s in pool_ids]
    train_transform=build_transforms('iwildcam',128,training=True)
    eval_loaders={}
    for split in ('val','id_val'):
        src=IWildCamDataset(ROOT/'data/iwildcam-wilds-v2',split)
        ds=IndexedDataset(src,src.records(),transform=build_transforms('iwildcam',128))
        eval_loaders[split]=make_loader(ds,LoaderConfig(batch_size=128,num_workers=0,shuffle=False,persistent_workers=False,seed=301))
    write(OUT/'environment.json',environment_info('mps'))
    write(OUT/'common_startup.json',dict(seconds=time.monotonic()-started,validation_counts={k:len(v.dataset) for k,v in eval_loaders.items()}))
    class PilotTrainer(Trainer):
        def budget_reason(self,elapsed=0): return guard() or super().budget_reason(elapsed)
        def checkpoint(self,path=None):
            with self.ledger.measure('checkpoint'): super().checkpoint(path)
        def validate(self,loader,*,split='tuning_validation',budget_check=None):
            metrics={}; self.model.eval()
            for name,vl in eval_loaders.items():
                zs=[]; ys=[]; ids=[]; t=time.monotonic()
                with torch.no_grad():
                    with self.ledger.measure('data_loading'): iterator=iter(vl)
                    while True:
                        if reason:=guard(): raise _BudgetReached(reason)
                        try:
                            with self.ledger.measure('data_loading'): batch=next(iterator)
                        except StopIteration: break
                        with self.ledger.measure('validation'):
                            z=self.model(batch['image'].to(device)); zs.append(z.cpu().numpy()); ys.append(batch['target'].numpy()); ids.extend(batch['sample_id'])
                            self.ledger.add_counts(forward_samples=len(z))
                with self.ledger.measure('metric_computation'):
                    metrics[name]=classification_metrics(np.concatenate(zs),np.concatenate(ys),sample_ids=ids)
                    metrics[name]['wall_seconds']=time.monotonic()-t
                write(self.run_dir/f'epoch_{self.state.epoch+1}_{name}.json',metrics[name])
                print(self.run_dir.name,'epoch',self.state.epoch+1,name,'top1',metrics[name]['top1_accuracy'],flush=True)
            self.latest_metrics=metrics
            return dict(loss=metrics['val']['cross_entropy'],accuracy=metrics['val']['top1_accuracy'],val=metrics['val'],id_val=metrics['id_val'])
    initialization_hash=None
    for cfg in RUNS:
        if guard(): break
        run_dir=OUT/cfg['name']; run_dir.mkdir(exist_ok=False)
        start=time.monotonic(); ledger=CostLedger('mps'); history=[]; failure=None
        random.seed(301); np.random.seed(301); torch.manual_seed(301)
        with ledger.measure('method_overhead'):
            model=build_model(ModelConfig('resnet18',182,128,301)).to(device)
            ih=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
            if initialization_hash is None: initialization_hash=ih
            assert ih==initialization_hash
            optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005)
            method=cfg['method']
            if method=='full': strategy=StaticStrategy(SelectionResult(pool_ids))
            elif method=='random':
                selected=np.random.RandomState(401).choice(len(pool_ids),int((1-cfg['prune_ratio'])*len(pool_ids)),replace=False)
                strategy=StaticStrategy(SelectionResult(tuple(pool_ids[i] for i in selected)))
            elif method=='infobatch': strategy=InfoBatchStrategy(pool_ids,3,401,cfg['prune_ratio'],.875)
            elif method=='repb': strategy=RePBStrategy(pool_ids,3,401,cfg['prune_ratio'],128)
            else: strategy=OrderDPStrategy(pool_ids,cfg['random_len_ratio'],cfg['top_q_ratio'],401)
        init_seconds=time.monotonic()-start
        trace=(run_dir/'processed_batches.jsonl').open('x')
        def hook(obs,state):
            trace.write(json.dumps(dict(epoch=state.epoch+1,step=state.optimizer_steps,sample_ids=obs.sample_ids,losses=obs.losses.tolist(),mean_loss=obs.mean_loss))+'\n'); trace.flush()
        def factory(epoch,selection):
            ids=selection.sample_ids
            selected=[lookup[s] for s in ids]
            ds=IndexedDataset(source,selected,transform=train_transform,weights=selection.weights)
            write(run_dir/f'epoch_{epoch+1}_selection.json',dict(sample_ids=ids,weights=selection.weights,metadata=dict(selection.metadata),count=len(ids)))
            return make_loader(PairedDataset(ds,epoch),LoaderConfig(batch_size=128,num_workers=0,shuffle=True,seed=301+epoch))
        def logger(event):
            if event['event']=='epoch':
                history.append(dict(event,cumulative_wall_seconds=time.monotonic()-start,processed_training_samples=trainer.state.processed_samples,cost=ledger.to_dict())); write(run_dir/'curves.json',history)
                print(cfg['name'],'completed_epoch',event['epoch']+1,'wall',time.monotonic()-start,flush=True)
        trainer=PilotTrainer(model,optimizer,device=device,ledger=ledger,strategy=strategy,hooks=[hook],observations=ObservationRequest(losses=True),logger=logger,
            config=TrainingConfig(max_epochs=3,checkpoint_path=str(run_dir/'checkpoint.pt')),
            checkpoint_identity=dict(config=cfg,pool_sha256=digest(OUT/'pool/pool.json'),seed=301))
        trainer.run_dir=run_dir
        write(run_dir/'startup.json',dict(config=cfg,initialization_sha256=ih,initialization_seconds=init_seconds))
        print('START',cfg['name'],flush=True)
        try: trainer.fit(factory,validation_loader=eval_loaders['val'],execute=True)
        except BaseException as exc: failure=repr(exc)
        finally:
            trace.close()
            state=asdict(trainer.state)
            if not np.isfinite(state['best_validation_loss']): state['best_validation_loss']=None
            write(run_dir/'result.json',dict(config=cfg,common=COMMON,complete=state['epoch']==3 and failure is None,failure=failure,state=state,
                initialization_sha256=ih,startup_seconds=init_seconds,wall_seconds=time.monotonic()-start,cost=ledger.to_dict(),memory=memory_snapshot('mps'),history=history,estimated_flops=None,
                checkpoint_sha256=digest(run_dir/'checkpoint.pt') if (run_dir/'checkpoint.pt').exists() else None))
            write(run_dir/'controller_cost.json',dict(wall_seconds=time.monotonic()-start,includes='initialization, training, both validations, checkpoints, result serialization',cumulative_experiment_seconds=time.monotonic()-started))
        print('END',cfg['name'],'epochs',state['epoch'],'failure',failure,flush=True)
        del trainer,model,optimizer,strategy; torch.mps.empty_cache()
        if failure or state['epoch']<3: break
    print('PILOT_WORKER_FINISHED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--freeze',action='store_true'); p.add_argument('--execute',action='store_true'); p.add_argument('--worker',action='store_true'); a=p.parse_args()
    if a.freeze: freeze()
    elif a.execute: sys.exit(supervise())
    elif a.worker: worker()
    else: p.error('Choose --freeze or --execute')
