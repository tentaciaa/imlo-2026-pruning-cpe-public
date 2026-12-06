"""Bounded CIFAR-100 pilot. Supervisor's durable 1800s budget includes smoke.

Only the official training pickle is opened. No torchvision dataset constructor.
"""
import argparse
from dataclasses import asdict
import hashlib
import fcntl
import json
import os
from pathlib import Path
import signal
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'results/baseline_pilot_20261127'
CONFIG = dict(pool_seed=1101, random_selection_seed=1201, scorer_seed=1301,
              target_seeds=[1401, 1402, 1403], pool_count=5000, retained_count=2500,
              target_epochs=10, scorer_epochs=5, batch_size=64, device='mps', precision='float32',
              architecture='resnet18_cifar_stem', initialization='scratch', resolution=32,
              num_classes=100, optimizer='SGD', lr=0.1, momentum=0.9, weight_decay=0.0005,
              scheduler='CosineAnnealingLR per epoch; T_max=planned trajectory epochs; eta_min=0',
              augmentation='RandomCrop(32,padding=4), RandomHorizontalFlip(p=.5)',
              normalization_mean=[.5071,.4867,.4408], normalization_std=[.2675,.2565,.2761],
              cpu_threads=4, interop_threads=1, workers=0, drop_last=False,
              deterministic_algorithms=True, deterministic_warn_only=True,
              reproducibility='Seeded; MPS unsupported deterministic operations warn; no bitwise guarantee',
              mps_memory_fraction=.25, stop_cap_seconds=1800, checkpoint_reserve_seconds=25,
              subset_policy='One fixed subset per method shared across 3 paired target seeds',
              scorer_estimator='One independent 5-epoch trajectory; not original multi-trajectory expectation',
              run_order='scorer acquisition, then seed-major full/random/el2n',
              evaluation='all 5000 tuning-validation examples every target epoch; final epoch primary',
              comparison='fixed epochs, not matched compute or optimizer steps',
              estimated_flops=None, flops_note='No validated analytical estimate for this CIFAR stem; counters recorded')


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def supervise(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'execution.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    budget_path = OUT / 'execution_budget.json'
    budget = json.loads(budget_path.read_text()) if budget_path.exists() else {'cap_seconds':1800, 'sessions':[]}
    if any(s['status']=='running' for s in budget['sessions']):
        raise RuntimeError('Unresolved running session: do not reset or hide its budget')
    spent = sum(s['wall_seconds'] for s in budget['sessions'])
    remaining = 1800 - spent
    if remaining <= 30:
        raise RuntimeError('Shared experimental budget exhausted')
    if any(s['mode']==mode for s in budget['sessions']):
        raise RuntimeError('No automatic repeated smoke or pilot; retain failed sessions')
    start = time.monotonic()
    session = dict(mode=mode, start_unix=time.time(), status='running', wall_seconds=remaining)
    budget['sessions'].append(session)
    write(budget_path,budget)
    limit = min(remaining,120) if mode=='smoke' else remaining
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0', PYTHONHASHSEED='0',
               PILOT_SUPERVISOR_PID=str(os.getpid()), PILOT_SUPERVISOR_DEADLINE=str(start+limit))
    with (OUT / (mode+'.log')).open('w') as log:
        process = subprocess.Popen([sys.executable, __file__, '--worker', mode, '--seconds', str(min(remaining,120) if mode=='smoke' else remaining)], stdout=log, stderr=subprocess.STDOUT, env=env)
        limit = min(remaining,120) if mode=='smoke' else remaining
        try:
            process.wait(timeout=max(.01,limit-(time.monotonic()-start)))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            session['hard_killed']=True
    session.update(wall_seconds=time.monotonic()-start, returncode=process.returncode, status='finished' if process.returncode==0 else 'failed_or_stopped')
    budget['remaining_seconds']=max(0,1800-sum(s['wall_seconds'] for s in budget['sessions']))
    write(budget_path,budget)
    print(json.dumps(session),flush=True)
    return process.returncode


def worker(mode, seconds):
    started=time.monotonic()
    if os.environ.get('PILOT_SUPERVISOR_PID')!=str(os.getppid()):
        raise RuntimeError('Worker requires its live direct supervisor')
    deadline=min(started+seconds,float(os.environ['PILOT_SUPERVISOR_DEADLINE']))-25
    import pickle
    import random
    import numpy as np
    import torch
    from PIL import Image
    from src.compute import CostLedger, memory_snapshot
    from src.data.manifest import DatasetManifest
    from src.data.loading import IndexedDataset, build_transforms, make_loader, LoaderConfig, loader_factory
    from src.selectors.pilot import build_pilot_pool
    from src.models import ModelConfig, build_model
    from src.training import Trainer, TrainingConfig
    from src.evaluation import classification_metrics
    from src.selectors import SelectionRequest
    from src.selectors.pilot import FullDatasetSelector, UniformRandomSelector, HighestScoreSelector
    from src.metrics import ScoringContext
    from src.metrics.pilot import EL2NScorer
    from src.utils.device import resolve_device, environment_info
    device=resolve_device('mps')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.mps.set_per_process_memory_fraction(.25)
    torch.use_deterministic_algorithms(True,warn_only=True)
    common=CostLedger('mps')
    def guard():
        if time.monotonic()>=deadline:
            return 'shared_pilot_budget'
        if max(torch.mps.driver_allocated_memory(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)>8*1024**3:
            return 'safe_memory_limit'
        return None
    def check():
        reason=guard()
        if reason: raise RuntimeError(reason)
    def seed(value):
        random.seed(value); np.random.seed(value); torch.manual_seed(value)
    class Source:
        def __init__(self):
            path=ROOT/'data/cifar-100-python/train'
            # Only training-source bytes: test integrity routines are never invoked.
            raw=path.read_bytes()
            if hashlib.md5(raw).hexdigest()!='16019d7e3df5f24257cddd939b257f8d':
                raise ValueError('Official CIFAR-100 train MD5 mismatch')
            self.hash=hashlib.sha256(raw).hexdigest()
            values=pickle.loads(raw,encoding='bytes')
            self.data=values[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1)
            self.targets=values[b'fine_labels']
        def __getitem__(self,i): return Image.fromarray(self.data[i]), self.targets[i]
    with common.measure('dataset_preprocessing'):
        manifest=DatasetManifest.load(ROOT/'data/manifests/cifar100.json')
        pool=build_pilot_pool(manifest,count=5000,seed=1101)
        source=Source()
        records={r.sample_id:r for r in manifest.records if r.source_split=='train'}
        pool_ids=tuple(pool['sample_ids'])
        validation_ids=manifest.splits['tuning_validation']
        assert not set(pool_ids)&set(validation_ids)
        assert len(validation_ids)==5000
    with common.measure('method_overhead'):
        write(OUT/'config.json',CONFIG)
        write(OUT/'pool.json',dict(pool,training_source_sha256=source.hash))
        write(OUT/(mode+'_environment.json'),environment_info('mps'))
        write(OUT/(mode+'_source_hashes.json'),{str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'src/selectors/pilot.py',ROOT/'src/metrics/pilot.py',ROOT/'src/training/__init__.py',ROOT/'src/models/__init__.py']})
    def dataset(ids,training):
        return IndexedDataset(source,[records[s] for s in ids],transform=build_transforms('cifar100',32,training=training))
    val_loader=make_loader(dataset(validation_ids,False),LoaderConfig(batch_size=64,shuffle=False))
    class PilotTrainer(Trainer):
        def budget_reason(self,elapsed=0):
            return guard() or super().budget_reason(elapsed)
        def checkpoint(self,path=None):
            with self.ledger.measure('checkpoint'):
                super().checkpoint(path)
        def validate(self,loader,*,split='tuning_validation',budget_check=None):
            from src.training import _BudgetReached
            self.model.eval(); logits=[]; labels=[]; ids=[]
            with self.ledger.measure('validation'),torch.no_grad():
                for batch in loader:
                    if reason:=guard(): raise _BudgetReached(reason)
                    z=self.model(batch['image'].to(device))
                    logits.append(z.cpu().numpy()); labels.append(batch['target'].numpy()); ids.extend(batch['sample_id'])
                    self.ledger.add_counts(forward_samples=len(z))
                metrics=classification_metrics(np.concatenate(logits),np.concatenate(labels),sample_ids=ids)
            return dict(metrics,loss=metrics['cross_entropy'],accuracy=metrics['top1_accuracy'])
    def train(name,ids,seed_value,epochs,validation=True,max_steps=None):
        check(); ledger=CostLedger('mps'); run_start=time.monotonic(); history=[]; detail={}; failure=None
        with ledger.measure('total'):
            with ledger.measure('method_overhead'):
                io_start=time.monotonic()
                if name.split('_')[0] in ('full','random','el2n'):
                    loaded=json.loads((OUT/(name.split('_')[0]+'_selection.json')).read_text())
                    assert tuple(loaded['sample_ids'])==tuple(ids)
                detail['selection_artifact_load_seconds']=time.monotonic()-io_start
                torch.mps.synchronize(); init_start=time.monotonic()
                seed(seed_value)
                model=build_model(ModelConfig(seed=seed_value)).to(device)
                torch.mps.synchronize(); detail['model_initialization_seconds']=time.monotonic()-init_start
                init_hash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
                optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005)
                scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
            def log(event):
                if event['event']=='epoch':
                    history.append(dict(event,cumulative_wall_seconds=time.monotonic()-run_start))
                    write(OUT/(name+'_curves.json'),history)
                    print(name,'epoch',event['epoch']+1,'accuracy',None if event['validation'] is None else event['validation']['accuracy'],flush=True)
            trainer=PilotTrainer(model,optimizer,device=device,ledger=ledger,scheduler=scheduler,
                config=TrainingConfig(max_epochs=epochs,max_steps=max_steps,checkpoint_path=str(OUT/(name+'.pt'))),
                logger=log,checkpoint_identity={'name':name,'seed':seed_value,'manifest_hash':manifest.manifest_hash})
            try:
                state=trainer.fit(loader_factory(dataset(ids,True),LoaderConfig(batch_size=64,seed=seed_value)),validation_loader=val_loader if validation else None,execute=True)
            except BaseException as exc:
                failure=repr(exc)
            finally:
                # Preserve state and partial counts even if synchronization or training fails.
                state=trainer.state
                summary=dict(name=name,seed=seed_value,initialization_sha256=init_hash,subset_count=len(ids),
                    planned_epochs=epochs,completed_epochs=state.epoch,optimizer_steps=state.optimizer_steps,
                    processed_training_samples=state.processed_samples,stop_reason=state.stop_reason,
                    complete=state.epoch==epochs and failure is None,failure=failure,history=history,wall_seconds=time.monotonic()-run_start,
                    memory=memory_snapshot('mps'),estimated_flops=None,detail=detail,
                    partial_cost=ledger.to_dict(),partial_timing_note='Active outer total not yet closed; wall_seconds supplies inclusive boundary, nested records diagnostic')
                write(OUT/(name+'_partial.json'),summary)
        artifact_start=time.monotonic()
        with ledger.measure('method_overhead'):
            checkpoint_hash=digest(OUT/(name+'.pt')) if (OUT/(name+'.pt')).exists() else None
            summary.update(checkpoint_sha256=checkpoint_hash,cost=ledger.to_dict(),wall_seconds=time.monotonic()-run_start)
            write(OUT/(name+'_result.json'),summary)
        detail['terminal_checkpoint_hash_and_result_storage_seconds']=time.monotonic()-artifact_start
        summary.update(cost=ledger.to_dict(),wall_seconds=time.monotonic()-run_start)
        # Final accounting receipt necessarily excludes its own small write; supervisor charges it.
        write(OUT/(name+'_result.json'),summary)
        if failure is not None:
            raise RuntimeError(f'Training failure preserved in {name}_result.json: {failure}')
        return model,summary
    write(OUT/(mode+'_common_cost.json'),common.to_dict())
    if mode=='smoke':
        model,result=train('smoke',pool_ids[:128],1501,10,validation=False,max_steps=2)
        smoke_ledger=CostLedger('mps')
        with smoke_ledger.measure('validation'),torch.no_grad():
            model.eval(); b=next(iter(val_loader)); z=model(b['image'].to(device)); metrics=classification_metrics(z.cpu().numpy(),b['target'].numpy())
            smoke_ledger.add_counts(forward_samples=64)
        write(OUT/'smoke_validation.json',dict(metrics=metrics,cost=smoke_ledger.to_dict(),memory=memory_snapshot('mps')))
        print('SMOKE_COMPLETE',flush=True)
        return
    acquisition=CostLedger('mps')
    acquisition_methods={}
    selections={}
    labels=tuple(records[s].target for s in pool_ids)
    for name,selector,count in [('full',FullDatasetSelector(),5000),('random',UniformRandomSelector(),2500)]:
        method_ledger=CostLedger('mps')
        start=time.monotonic()
        with method_ledger.measure('total'):
            selected=selector.select(SelectionRequest(pool_ids,retained_count=count,seed=1201,labels=labels,config={'eligible_ids':pool_ids},ledger=method_ledger))
            selections[name]=selected.sample_ids
            with method_ledger.measure('method_overhead'):
                write(OUT/(name+'_selection.json'),dict(sample_ids=selected.sample_ids,metadata=dict(selected.metadata),class_distribution=np.bincount([records[s].target for s in selected.sample_ids],minlength=100).tolist()))
        acquisition_methods[name]=dict(wall_seconds=time.monotonic()-start,cost=method_ledger.to_dict())
        write(OUT/'selection_acquisition_cost.json',acquisition_methods)
    scorer,scorer_result=train('scorer',pool_ids,1301,5,validation=False)
    if not scorer_result['complete']: return
    scoring_start=time.monotonic()
    with acquisition.measure('total'):
        with acquisition.measure('checkpoint'):
            from src.training import load_checkpoint
            fixed=load_checkpoint(OUT/'scorer.pt',trusted=True)
            assert fixed['state']['epoch']==5
            scorer.load_state_dict(fixed['model'])
            del fixed
        with acquisition.measure('forward'),torch.no_grad():
            scorer.eval(); ps=[]; ys=[]; scoring_ids=[]
            for b in make_loader(dataset(pool_ids,False),LoaderConfig(batch_size=64,shuffle=False)):
                check(); ps.append(scorer(b['image'].to(device)).softmax(1).cpu()); ys.append(b['target']); scoring_ids.extend(b['sample_id'])
                acquisition.add_counts(forward_samples=len(b['target']))
        scores=EL2NScorer().score(ScoringContext(tuple(scoring_ids),probabilities=torch.cat(ps),labels=torch.cat(ys),checkpoint={'path':'scorer.pt','sha256':scorer_result['checkpoint_sha256'],'epochs':5,'seed':1301},config={'eligible_ids':pool_ids},ledger=acquisition))
        chosen=HighestScoreSelector().select(SelectionRequest(pool_ids,retained_count=2500,scores=scores,labels=labels,config={'eligible_ids':pool_ids},ledger=acquisition))
        selections['el2n']=chosen.sample_ids
        with acquisition.measure('method_overhead'):
            write(OUT/'scores.json',dict(sample_ids=scores.sample_ids,scores=scores.scores,metadata=dict(scores.metadata)))
            write(OUT/'el2n_selection.json',dict(sample_ids=chosen.sample_ids,metadata=dict(chosen.metadata),class_distribution=np.bincount([records[s].target for s in chosen.sample_ids],minlength=100).tolist()))
    acquisition_methods['el2n']=dict(wall_seconds=scorer_result['wall_seconds']+time.monotonic()-scoring_start,cost=acquisition.to_dict(),scorer_cost=scorer_result['cost'],scorer_wall_seconds=scorer_result['wall_seconds'])
    write(OUT/'acquisition_cost.json',acquisition_methods)
    del scorer,ps,ys; torch.mps.empty_cache()
    for target_seed in CONFIG['target_seeds']:
        for name in ('full','random','el2n'):
            if guard(): return
            model,result=train(f'{name}_{target_seed}',selections[name],target_seed,10)
            del model; torch.mps.empty_cache()
            if not result['complete']: return
    print('PILOT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['smoke','pilot']); p.add_argument('--worker',choices=['smoke','pilot']); p.add_argument('--seconds',type=float); args=p.parse_args()
    if args.worker: worker(args.worker,args.seconds)
    elif args.mode: sys.exit(supervise(args.mode))
    else: p.error('--mode required')
