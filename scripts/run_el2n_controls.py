"""Preregistered bounded controls; old pilot artifacts are read-only inputs."""
import os, sys, json, time, hashlib, math, subprocess, fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
OLD=ROOT/'results/baseline_pilot_20261127'; OUT=ROOT/'results/el2n_controls_20261127'
def write(path,x):
 p=Path(path); q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(x,indent=2,allow_nan=False)); q.replace(p)
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=True)
 lock=(OUT/'execution.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (OUT/'execution.json').exists(): raise RuntimeError('No automatic repeat of control execution')
 start=time.monotonic(); receipt={'status':'running','cap_seconds':600,'start_unix':time.time()}; write(OUT/'execution.json',receipt)
 env=dict(os.environ,PYTORCH_ENABLE_MPS_FALLBACK='0',PYTHONHASHSEED='0',CONTROLS_DEADLINE=str(start+575))
 with (OUT/'execution.log').open('w') as log:
  p=subprocess.Popen([sys.executable,__file__,'--worker'],stdout=log,stderr=subprocess.STDOUT,env=env)
  try: p.wait(timeout=600)
  except subprocess.TimeoutExpired: p.kill();p.wait()
 receipt.update(status='complete' if p.returncode==0 else 'failed',returncode=p.returncode,wall_seconds=time.monotonic()-start);write(OUT/'execution.json',receipt);print(receipt)
 return p.returncode

def worker():
 import pickle,random,resource
 import numpy as np
 import torch
 from PIL import Image
 from src.compute import CostLedger,memory_snapshot
 from src.data.manifest import DatasetManifest
 from src.data.loading import IndexedDataset,build_transforms,make_loader,LoaderConfig,loader_factory
 from src.models import ModelConfig,build_model
 from src.training import Trainer,TrainingConfig
 from src.evaluation import classification_metrics
 from src.utils.device import resolve_device,environment_info
 device=resolve_device('mps'); torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.mps.set_per_process_memory_fraction(.25);torch.use_deterministic_algorithms(True,warn_only=True)
 def guard():
  if time.monotonic()>float(os.environ['CONTROLS_DEADLINE']): raise RuntimeError('600 second shared control budget')
  if max(torch.mps.driver_allocated_memory(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)>8*1024**3: raise RuntimeError('8 GiB memory cap')
 manifest=DatasetManifest.load(ROOT/'data/manifests/cifar100.json'); records={r.sample_id:r for r in manifest.records if r.source_split=='train'}
 pool=read(OLD/'pool.json')['sample_ids']; validation=manifest.splits['tuning_validation']; assert len(pool)==5000 and len(validation)==5000 and not set(pool)&set(validation)
 raw=(ROOT/'data/cifar-100-python/train').read_bytes();assert hashlib.md5(raw).hexdigest()=='16019d7e3df5f24257cddd939b257f8d'
 data=pickle.loads(raw,encoding='bytes'); images=data[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1); labels=data[b'fine_labels']
 class Source:
  def __getitem__(self,i):return Image.fromarray(images[i]),labels[i]
 def dataset(ids,training):return IndexedDataset(Source(),[records[s] for s in ids],transform=build_transforms('cifar100',32,training=training))
 val=make_loader(dataset(validation,False),LoaderConfig(batch_size=64,shuffle=False))
 write(OUT/'environment.json',environment_info('mps'))
 inputs=[OLD/'config.json',OLD/'pool.json',OLD/'scores.json',OLD/'acquisition_cost.json']+[OLD/f'{m}_{s}_result.json' for s in [1401,1402,1403] for m in ['full','random','el2n']]
 write(OUT/'source_hashes.json',{str(p.relative_to(ROOT)):sha(p) for p in inputs+[Path(__file__),ROOT/'research/EL2N_CONTROLS.md']})
 for seed in [1401,1402,1403]:
  guard(); start=time.monotonic(); random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  model=build_model(ModelConfig(seed=seed)).to(device)
  initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
  assert initial==read(OLD/f'random_{seed}_result.json')['initialization_sha256']==read(OLD/f'el2n_{seed}_result.json')['initialization_sha256']
  optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005)
  scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda step:(1+math.cos(math.pi*min(step//40,10)/10))/2)
  ledger=CostLedger('mps'); history=[]
  def hook(observation,state):
   guard()
   if state.optimizer_steps%40:return
   model.eval();zs=[];ys=[];ids=[]
   with ledger.measure('validation'),torch.no_grad():
    for b in val:
     guard();z=model(b['image'].to(device));zs.append(z.cpu().numpy());ys.append(b['target'].numpy());ids.extend(b['sample_id']);ledger.add_counts(forward_samples=len(z))
    metrics=classification_metrics(np.concatenate(zs),np.concatenate(ys),sample_ids=ids);metrics.update(loss=metrics['cross_entropy'],accuracy=metrics['top1_accuracy'])
   if metrics['loss']<trainer.state.best_validation_loss:
    trainer.state.best_validation_loss=metrics['loss']
    with ledger.measure('checkpoint'):trainer._capture_best(metrics)
   history.append(dict(steps=state.optimizer_steps,validation=metrics,cumulative_wall_seconds=time.monotonic()-start,lr=optimizer.param_groups[0]['lr']))
   write(OUT/f'full400_{seed}_curves.json',history);print(seed,state.optimizer_steps,metrics['accuracy'],flush=True);model.train()
  trainer=Trainer(model,optimizer,device=device,ledger=ledger,scheduler=scheduler,hooks=[hook],config=TrainingConfig(max_epochs=6,max_steps=400,scheduler_interval='step',checkpoint_path=str(OUT/f'full400_{seed}.pt')))
  state=trainer.fit(loader_factory(dataset(pool,True),LoaderConfig(batch_size=64,seed=seed)),execute=True)
  assert state.optimizer_steps==400 and len(history)==10
  write(OUT/f'full400_{seed}_result.json',dict(seed=seed,initialization_sha256=initial,optimizer_steps=state.optimizer_steps,processed_training_samples=state.processed_samples,completed_full_epochs=state.epoch,history=history,wall_seconds=time.monotonic()-start,cost=ledger.to_dict(),memory=memory_snapshot('mps'),complete=True))
  del trainer,model,optimizer,scheduler;torch.mps.empty_cache()
 print('CONTROLS_COMPLETE',flush=True)
if __name__=='__main__':
 if '--worker' in sys.argv:worker()
 else:sys.exit(main())
