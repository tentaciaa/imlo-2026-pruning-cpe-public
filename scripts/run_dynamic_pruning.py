"""Single supervised train-only execution, including smoke within a dual-clock cap."""
import os, sys, json, time, hashlib, math, subprocess, fcntl, traceback, signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/dynamic_pruning_20261130'
def write(path,x):
 p=Path(path);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
def read(p):return json.loads(Path(p).read_text())
def main():
 OUT.mkdir(exist_ok=True);lock=(OUT/'execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (OUT/'execution.json').exists():raise RuntimeError('No automatic repeat permitted')
 sources=['scripts/run_dynamic_pruning.py','src/strategies/infobatch.py','src/strategies/repb.py','src/strategies/orderdp.py','src/training/__init__.py','src/data/loading.py','src/models/__init__.py','results/dynamic_pruning_20261130/preregistered_config.json']
 write(OUT/'source_fingerprints.json',{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources})
 mono=time.monotonic();civil=time.time();receipt=dict(status='running',start_unix=civil,cap_seconds=7200);write(OUT/'execution.json',receipt)
 env=dict(os.environ,PYTORCH_ENABLE_MPS_FALLBACK='0',PYTHONHASHSEED='0',DYNAMIC_MONO_START=str(mono),DYNAMIC_CIVIL_START=str(civil),OPENBLAS_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',OMP_NUM_THREADS='4')
 p=None
 try:
  with (OUT/'execution.log').open('w') as log:
   p=subprocess.Popen([sys.executable,__file__,'--worker'],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
   while p.poll() is None:
    remaining=7200-max(time.monotonic()-mono,time.time()-civil)
    if remaining<=5:break
    try:p.wait(timeout=min(1,remaining-5))
    except subprocess.TimeoutExpired:pass
 except BaseException as exc:receipt['supervisor_failure']=repr(exc)
 finally:
  if p is not None and p.poll() is None:
   os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(timeout=2)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
  receipt.update(status='complete' if p is not None and p.returncode==0 else 'partial_or_failed',returncode=None if p is None else p.returncode,wall_seconds=time.monotonic()-mono,civil_elapsed_seconds=time.time()-civil);write(OUT/'execution.json',receipt);print(receipt,flush=True)
 return receipt['returncode'] or (0 if receipt['status']=='complete' else 1)

def worker():
 import pickle,random,resource
 import numpy as np
 import torch
 from PIL import Image
 from src.compute import CostLedger,memory_snapshot
 from src.data.manifest import DatasetManifest
 from src.data.splits import stratified_indices
 from src.data.loading import IndexedDataset,build_transforms,make_loader,LoaderConfig,loader_factory
 from src.models import ModelConfig,build_model
 from src.training import Trainer,TrainingConfig,ObservationRequest
 from src.utils.device import resolve_device,environment_info
 from src.strategies.infobatch import InfoBatchStrategy
 from src.strategies.repb import RePBStrategy
 from src.strategies.orderdp import OrderDPStrategy
 device=resolve_device('mps');torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.mps.set_per_process_memory_fraction(.25);torch.use_deterministic_algorithms(True,warn_only=True)
 def guard():
  if max(time.monotonic()-float(os.environ['DYNAMIC_MONO_START']),time.time()-float(os.environ['DYNAMIC_CIVIL_START']))>=7160:raise RuntimeError('Shared dual-clock two-hour budget reached')
  if max(torch.mps.driver_allocated_memory(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)>8*1024**3:raise RuntimeError('8GiB memory guard')
 setup=time.monotonic();manifest=DatasetManifest.load(ROOT/'data/manifests/cifar100.json');records={r.sample_id:r for r in manifest.records if r.source_split=='train'}
 validation=list(manifest.splits['tuning_validation']);raw=(ROOT/'data/cifar-100-python/train').read_bytes();assert hashlib.md5(raw).hexdigest()=='16019d7e3df5f24257cddd939b257f8d'
 data=pickle.loads(raw,encoding='bytes');images=data[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1);labels=data[b'fine_labels'];del raw,data
 index_id={r.original_index:sid for sid,r in records.items()};excluded={records[s].original_index for s in validation}
 pool=[index_id[i] for i in stratified_indices(labels,10000,2101,[i for i in range(50000) if i not in excluded])];old=read(ROOT/'results/modern_pruning_20261127/pool.json')
 assert pool==old['sample_ids'] and validation==old['validation_ids'] and len(validation)==5000 and not set(pool)&set(validation)
 class Source:
  def __getitem__(self,i):return Image.fromarray(images[i]),labels[i]
 def dataset(ids,training):return IndexedDataset(Source(),[records[s] for s in ids],transform=build_transforms('cifar100',32,training=training))
 val=make_loader(dataset(validation,False),LoaderConfig(batch_size=64,shuffle=False))
 write(OUT/'pool.json',dict(sample_ids=pool,validation_ids=validation))
 environment=environment_info('mps');priorenv=read(ROOT/'results/modern_pruning_20261127/environment.json')
 for key in ['torch_version','dependencies','selected_hardware','execution_conditions']:assert environment[key]==priorenv[key],f'Incompatible prior environment {key}'
 write(OUT/'environment.json',environment);write(OUT/'setup_cost.json',dict(wall_seconds=time.monotonic()-setup,official_test_access=False))
 compatibility={}
 for method in ['full','random','dual','dual_beta','infomax']:
  for seed in [2401,2402,2403]:
   path=ROOT/f'results/modern_pruning_20261127/{method}_{seed}_result.json';r=read(path);assert r['complete'] and r['completed_epochs']==30
   compatibility[f'{method}_{seed}']=dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),initialization_sha256=r['initialization_sha256'])
 write(OUT/'compatibility.json',dict(pool_exact_match=True,validation_exact_match=True,environment_exact_match=True,prior_runs=compatibility,schedule='epoch fractional cosine equals existing per-step cosine for fixed membership; dynamic epoch lengths differ'))
 def train(method,seed,ids,epochs,smoke=False):
  guard();t=time.monotonic();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);model=build_model(ModelConfig(seed=seed)).to(device)
  initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest();assert initial==compatibility[f'full_{seed}']['initialization_sha256']
  optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005,nesterov=True)
  if method=='infobatch':strategy=InfoBatchStrategy(ids,num_epochs=epochs,seed=seed,prune_ratio=.5,delta=.875)
  elif method=='repb':
   repb_ids=list(np.random.default_rng(2201).permutation(ids));strategy=RePBStrategy(repb_ids,num_epochs=epochs,seed=seed,prune_ratio=.6,window_size=128)
  else:strategy=OrderDPStrategy(ids,random_len_ratio=.8,top_q_ratio=.625,seed=seed)
  name=('smoke_' if smoke else '')+f'{method}_{seed}';ledger=CostLedger('mps');history=[];epoch_losses=[];selection_rows=[]
  eventfile=(OUT/f'{name}_steps.jsonl').open('w');base_factory=loader_factory(dataset(ids,True),LoaderConfig(batch_size=64,seed=seed,shuffle=False));current_batches=0
  def factory(epoch,selection):
   nonlocal current_batches
   guard();loader=base_factory(epoch,selection);current_batches=len(loader);weights=np.ones(len(selection.sample_ids)) if selection.weights is None else np.array(selection.weights)
   row=dict(epoch=epoch+1,selected_count=len(selection.sample_ids),retained_fraction=len(selection.sample_ids)/len(ids),batches=current_batches,weights_min=float(weights.min()),weights_max=float(weights.max()),weights_sum=float(weights.sum()),sample_ids=list(selection.sample_ids),metadata=getattr(selection,'metadata',{}))
   selection_rows.append(row);write(OUT/f'{name}_selections.json',selection_rows);return loader
  class Scheduler:
   def step(self):
    progress=(trainer.state.epoch+trainer.state.batch_in_epoch/current_batches)/epochs
    for group in optimizer.param_groups:group['lr']=.1*(1+math.cos(math.pi*min(progress,1)))/2
   def state_dict(self):return {'schedule':'epoch_fraction_cosine','epochs':epochs}
  def hook(observation,state):guard();epoch_losses.append(observation.mean_loss)
  def logger(event):
   if event['event']=='step':eventfile.write(json.dumps(dict(event,wall_seconds=time.monotonic()-t))+'\n')
   if event['event']=='epoch':
    row=dict(event,epoch=event['epoch']+1,wall_seconds=time.monotonic()-t,global_wall_seconds=time.monotonic()-float(os.environ['DYNAMIC_MONO_START']),lr=optimizer.param_groups[0]['lr'],train_loss=float(np.mean(epoch_losses)),processed_training_samples=trainer.state.processed_samples,selected_count=selection_rows[-1]['selected_count'])
    epoch_losses.clear();history.append(row);write(OUT/f'{name}_curves.json',history);eventfile.flush();print(name,row['epoch'],row['steps'],row['validation'],round(row['wall_seconds'],2),flush=True)
  class GuardedTrainer(Trainer):
   def budget_reason(self,elapsed=0):guard();return super().budget_reason(elapsed)
  trainer=GuardedTrainer(model,optimizer,device=device,ledger=ledger,scheduler=Scheduler(),strategy=strategy,hooks=[hook],logger=logger,observations=ObservationRequest(losses=True),config=TrainingConfig(max_epochs=epochs,scheduler_interval='step',checkpoint_path=str(OUT/f'{name}.pt')))
  failure=None
  try:state=trainer.fit(factory,validation_loader=None if smoke else val,execute=True)
  except BaseException as exc:failure=repr(exc);state=trainer.state
  finally:
   eventfile.close();write(OUT/f'{name}_cost.json',ledger.to_dict());result=dict(name=name,seed=seed,initialization_sha256=initial,pool_count=len(ids),planned_epochs=epochs,completed_epochs=state.epoch,optimizer_steps=state.optimizer_steps,processed_training_samples=state.processed_samples,complete=failure is None and state.epoch==epochs,failure=failure,history=history,wall_seconds=time.monotonic()-t,memory=memory_snapshot('mps'));write(OUT/f'{name}_result.json',result)
  if failure:raise RuntimeError(failure)
  assert state.epoch==epochs
  del trainer,optimizer,model;torch.mps.empty_cache()
 smoke_start=time.monotonic()
 for method in ['infobatch','repb','orderdp']:train(method,2401,pool[:256],3,smoke=True)
 write(OUT/'smoke_status.json',dict(passed=True,wall_seconds=time.monotonic()-smoke_start,note='256 eligible train images, 3 epochs each, mechanical only'))
 for seed in [2401,2402,2403]:
  for method in ['infobatch','repb','orderdp']:train(method,seed,pool,30)
 write(OUT/'worker_complete.json',dict(complete=True,global_wall_seconds=time.monotonic()-float(os.environ['DYNAMIC_MONO_START'])))
if __name__=='__main__':
 if '--worker' in sys.argv:
  try:worker()
  except BaseException:
   write(OUT/'failure.json',dict(traceback=traceback.format_exc()));raise
 else:sys.exit(main())
