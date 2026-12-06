"""Single bounded execution: train-only modern pruning experiment."""
import os, sys, json, time, hashlib, math, subprocess, fcntl, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/modern_pruning_20261127'
def write(path,x):
 p=Path(path);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
def read(p):return json.loads(Path(p).read_text())
def main():
 OUT.mkdir(exist_ok=True);lock=(OUT/'execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (OUT/'execution.json').exists():raise RuntimeError('No automatic repeat permitted')
 t=time.monotonic();receipt=dict(status='running',start_unix=time.time(),cap_seconds=7200);write(OUT/'execution.json',receipt)
 env=dict(os.environ,PYTORCH_ENABLE_MPS_FALLBACK='0',PYTHONHASHSEED='0',MODERN_DEADLINE=str(t+7160),MODERN_START=str(t),OPENBLAS_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',OMP_NUM_THREADS='4')
 with (OUT/'execution.log').open('w') as log:
  p=subprocess.Popen([sys.executable,__file__,'--worker'],stdout=log,stderr=subprocess.STDOUT,env=env)
  try:p.wait(timeout=max(1,7200-(time.monotonic()-t)))
  except subprocess.TimeoutExpired:
   p.terminate()
   try:p.wait(timeout=5)
   except subprocess.TimeoutExpired:p.kill();p.wait()
 receipt.update(status='complete' if p.returncode==0 else 'partial_or_failed',returncode=p.returncode,wall_seconds=time.monotonic()-t);write(OUT/'execution.json',receipt);print(receipt,flush=True)
 return p.returncode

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
 device=resolve_device('mps');torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.mps.set_per_process_memory_fraction(.25);torch.use_deterministic_algorithms(True,warn_only=True)
 def guard():
  if time.monotonic()>float(os.environ['MODERN_DEADLINE']):raise RuntimeError('Shared two-hour experiment budget reached')
  if max(torch.mps.driver_allocated_memory(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)>8*1024**3:raise RuntimeError('8GiB memory guard')
 setup=time.monotonic();manifest=DatasetManifest.load(ROOT/'data/manifests/cifar100.json');records={r.sample_id:r for r in manifest.records if r.source_split=='train'}
 validation=manifest.splits['tuning_validation'];raw=(ROOT/'data/cifar-100-python/train').read_bytes();assert hashlib.md5(raw).hexdigest()=='16019d7e3df5f24257cddd939b257f8d'
 data=pickle.loads(raw,encoding='bytes');images=data[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1);labels=data[b'fine_labels'];del raw,data
 index_id={r.original_index:sid for sid,r in records.items()};excluded={records[s].original_index for s in validation}
 pool=[index_id[i] for i in stratified_indices(labels,10000,2101,[i for i in range(50000) if i not in excluded])];oldpool=read(ROOT/'results/baseline_pilot_20261127/pool.json')['sample_ids']
 assert len(validation)==5000 and not set(pool)&set(validation)
 class Source:
  def __getitem__(self,i):return Image.fromarray(images[i]),labels[i]
 def dataset(ids,training):return IndexedDataset(Source(),[records[s] for s in ids],transform=build_transforms('cifar100',32,training=training))
 val=make_loader(dataset(validation,False),LoaderConfig(batch_size=64,shuffle=False))
 write(OUT/'pool.json',dict(sample_ids=pool,validation_ids=validation,class_counts={str(c):sum(records[s].target==c for s in pool) for c in range(100)}))
 write(OUT/'environment.json',environment_info('mps'));write(OUT/'setup_cost.json',dict(wall_seconds=time.monotonic()-setup,official_test_access=False,source='local official train batch only'))
 def train(name,ids,seed,epochs,*,capture=False,horizon_epochs=None,max_steps=None,validate=True):
  guard();t=time.monotonic();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);model=build_model(ModelConfig(seed=seed)).to(device)
  initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
  optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=.0005,nesterov=True)
  steps_epoch=math.ceil(len(ids)/64);horizon=max_steps or (horizon_epochs or epochs)*steps_epoch
  scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda step:(1+math.cos(math.pi*min(step,horizon)/horizon))/2)
  ledger=CostLedger('mps');history=[];lookup={s:i for i,s in enumerate(ids)};trajectory=np.full((epochs,len(ids)),np.nan,dtype=np.float32) if capture else None
  epoch_losses=[];eventfile=(OUT/f'{name}_steps.jsonl').open('w')
  def hook(observation,state):
   guard();epoch_losses.append(observation.mean_loss)
   if capture:
    ix=[lookup[s] for s in observation.sample_ids];ys=[records[s].target for s in observation.sample_ids]
    trajectory[state.epoch,ix]=observation.probabilities.numpy()[np.arange(len(ix)),ys]
  def logger(event):
   if event['event']=='step':eventfile.write(json.dumps(dict(event,wall_seconds=time.monotonic()-t))+'\n')
   if event['event']=='epoch':
    row=dict(event,epoch=event['epoch']+1,wall_seconds=time.monotonic()-t,global_wall_seconds=time.monotonic()-float(os.environ['MODERN_START']),lr=optimizer.param_groups[0]['lr'],train_loss=float(np.mean(epoch_losses)),processed_training_samples=trainer.state.processed_samples)
    epoch_losses.clear();history.append(row);write(OUT/f'{name}_curves.json',history);eventfile.flush();print(name,row['epoch'],row['steps'],row['validation'],round(row['wall_seconds'],2),flush=True)
    if capture:np.save(OUT/f'{name}_trajectory.npy',trajectory)
  trainer=Trainer(model,optimizer,device=device,ledger=ledger,scheduler=scheduler,hooks=[hook],logger=logger,observations=ObservationRequest(probabilities=capture),config=TrainingConfig(max_epochs=epochs,max_steps=max_steps,scheduler_interval='step',checkpoint_path=str(OUT/f'{name}.pt')))
  failure=None
  try:
   state=trainer.fit(loader_factory(dataset(ids,True),LoaderConfig(batch_size=64,seed=seed)),validation_loader=val if validate else None,execute=True)
   if max_steps and validate:
    guard();metrics=trainer.validate(val,budget_check=lambda: guard());history.append(dict(event='terminal',epoch=state.epoch,steps=state.optimizer_steps,validation=metrics,wall_seconds=time.monotonic()-t,processed_training_samples=state.processed_samples,lr=optimizer.param_groups[0]['lr']));write(OUT/f'{name}_curves.json',history)
  except BaseException as exc:failure=repr(exc);state=trainer.state
  finally:
   eventfile.close();write(OUT/f'{name}_cost.json',ledger.to_dict());result=dict(name=name,seed=seed,initialization_sha256=initial,subset_count=len(ids),planned_epochs=epochs,completed_epochs=state.epoch,optimizer_steps=state.optimizer_steps,processed_training_samples=state.processed_samples,complete=failure is None and (state.optimizer_steps==max_steps if max_steps else state.epoch==epochs),failure=failure,history=history,wall_seconds=time.monotonic()-t,memory=memory_snapshot('mps'));write(OUT/f'{name}_result.json',result)
  if failure:raise RuntimeError(failure)
  del trainer,optimizer,scheduler;torch.mps.empty_cache()
  return model,trajectory,result
 def extract(model,ids,name):
  t=time.monotonic();features=[];probs=[];model.eval();captured=[]
  handle=model.avgpool.register_forward_hook(lambda module,args,output:captured.append(output.flatten(1).detach().cpu().numpy()))
  try:
   with torch.no_grad():
    for b in make_loader(dataset(ids,False),LoaderConfig(batch_size=64,shuffle=False)):
     guard();probs.append(model(b['image'].to(device)).softmax(1).cpu().numpy());features.append(captured.pop())
  finally:handle.remove()
  features=np.concatenate(features);probs=np.concatenate(probs);ys=np.array([records[s].target for s in ids]);onehot=np.eye(100)[ys];importance=np.linalg.norm(probs-onehot,axis=1)
  np.savez_compressed(OUT/f'{name}_representations.npz',features=features,probabilities=probs,el2n=importance)
  write(OUT/f'{name}_extraction_cost.json',dict(wall_seconds=time.monotonic()-t,forward_samples=len(ids),representation_shape=list(features.shape)))
  return features,importance
 # Algorithm imports are pure numerical adapters, never dataset loaders.
 from src.metrics.dual import dual_scores,select_dual,select_dual_beta,dual_beta_probabilities
 from src.selectors.infomax import select_infomax
 def select(ids,trajectory,features,importance,prefix,window):
  selections={'full':list(ids)};costs={};t=time.monotonic();rng=np.random.default_rng(2201);selections['random']=[ids[i] for i in sorted(rng.choice(len(ids),len(ids)//2,replace=False))];costs['random']=time.monotonic()-t
  t=time.monotonic();scores=dual_scores(trajectory,window_size=window,expected_epochs=len(trajectory));np.save(OUT/f'{prefix}_dual_scores.npy',scores);score_seconds=time.monotonic()-t
  t=time.monotonic();ix=select_dual(scores,len(ids)//2);selections['dual']=[ids[i] for i in ix];costs['dual']=time.monotonic()-t+score_seconds
  t=time.monotonic();ix=select_dual_beta(trajectory,scores,len(ids)//2,seed=2201,c_d=4,variant='official_code',expected_epochs=len(trajectory));_,meta=dual_beta_probabilities(trajectory,scores,.5,c_d=4,variant='official_code',expected_epochs=len(trajectory));selections['dual_beta']=[ids[i] for i in ix];costs['dual_beta']=time.monotonic()-t+score_seconds;write(OUT/f'{prefix}_beta_metadata.json',meta)
  t=time.monotonic();ix,meta=select_infomax(features,importance,len(ids)//2,sample_ids=ids,alpha=.3,iterations=20,neighbors=5,partitions=1,seed=2201);selections['infomax']=[ids[i] for i in ix];costs['infomax']=time.monotonic()-t;write(OUT/f'{prefix}_infomax_metadata.json',meta)
  for method,selected in selections.items():
   assert len(selected)==len(set(selected)) and set(selected)<=set(ids)
  write(OUT/f'{prefix}_selections.json',selections);write(OUT/f'{prefix}_selection_costs.json',costs);return selections
 smoke_start=time.monotonic();model,traj,_=train('smoke_scorer',oldpool,2301,2,capture=True,horizon_epochs=200,validate=False);features,importance=extract(model,oldpool,'smoke');del model;torch.mps.empty_cache()
 selections=select(oldpool,traj,features,importance,'smoke',2)
 for method,ids in selections.items():
  model,_,r=train('smoke_'+method,ids,2401,1,max_steps=2,validate=False);del model;torch.mps.empty_cache();assert r['optimizer_steps']==2
 write(OUT/'smoke_status.json',dict(passed=True,wall_seconds=time.monotonic()-smoke_start,note='Reduced two-epoch window2 mechanical smoke only; not scientific DUAL scores'))
 model,traj,_=train('scorer',pool,2301,30,capture=True,horizon_epochs=200,validate=False);features,importance=extract(model,pool,'scorer');del model;torch.mps.empty_cache();selections=select(pool,traj,features,importance,'main',10)
 for seed in [2401,2402,2403]:
  for method in ['full','random','dual','dual_beta','infomax']:
   model,_,_=train(f'{method}_{seed}',selections[method],seed,30);del model;torch.mps.empty_cache()
 # Equal-step full controls are run only after every primary target is complete.
 for seed in [2401,2402,2403]:
  model,_,_=train(f'full2370_{seed}',pool,seed,16,max_steps=2370);del model;torch.mps.empty_cache()
 write(OUT/'worker_complete.json',dict(complete=True,global_wall_seconds=time.monotonic()-float(os.environ['MODERN_START'])))
if __name__=='__main__':
 if '--worker' in sys.argv:
  try:worker()
  except BaseException:
   write(OUT/'failure.json',dict(traceback=traceback.format_exc()));raise
 else:sys.exit(main())
