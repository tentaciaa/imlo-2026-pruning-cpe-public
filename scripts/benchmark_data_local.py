"""Bounded local pipeline/system probes; never open official CIFAR test files."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import shutil
import statistics
import sys
import subprocess
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from src.data.manifest import DatasetManifest
from src.data.loading import IndexedDataset, build_transforms, make_loader, LoaderConfig
from src.utils.device import environment_info, resolve_device, synchronize

class TrainOnlyCIFAR:
    def __init__(self, root):
        directory=Path(root)/'cifar-100-python'
        self.hashes={}
        for name, expected in [('train','16019d7e3df5f24257cddd939b257f8d'),('meta','7973b15100ade9c7d40fb424638fde48')]:
            actual=hashlib.md5((directory/name).read_bytes()).hexdigest()
            if actual != expected: raise ValueError(f'{name} MD5 mismatch')
            self.hashes[name]=actual
        with (directory/'train').open('rb') as stream: payload=pickle.load(stream,encoding='latin1')
        self.data=payload['data'].reshape(-1,3,32,32).transpose(0,2,3,1)
        self.targets=payload['fine_labels']
    def __len__(self): return len(self.targets)
    def __getitem__(self,index): return Image.fromarray(self.data[index]),self.targets[index]

def prepare():
    manifest_path=Path('data/manifests/cifar100.json')
    before=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest=DatasetManifest.load(manifest_path)
    source=TrainOnlyCIFAR('data')
    lookup={r.sample_id:r for r in manifest.records}
    counts={name:dict(sorted(Counter(lookup[s].target for s in ids).items())) for name,ids in manifest.splits.items()}
    eligible=[lookup[s] for s in manifest.splits['train']]
    assert len(eligible)==45000 and len(source)==50000
    assert all(r.source_split=='train' and source.targets[r.original_index]==r.target for r in manifest.records if r.source_split=='train')
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest()==before
    return manifest,source,eligible,{'manifest_sha256':before,'manifest_hash':manifest.manifest_hash,'split_counts':{k:len(v) for k,v in manifest.splits.items()},'class_counts':counts,'verified_md5':source.hashes,'official_test_accessed':False,'test_integrity':'not rechecked; official test file was not opened','train_labels_match_manifest':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--training-batch',type=int,default=64);p.add_argument('--output',default='results/hardware_local_20261127/data_system.json');args=p.parse_args()
    manifest,source,records,verification=prepare()
    report={'environment':environment_info(),'dataset_verification':verification,'disk_bytes':dict(zip(('total','used','free'),shutil.disk_usage('.'))),'rows':[],'host_memory_observation':{'vm_stat':subprocess.run(['vm_stat'],capture_output=True,text=True,check=True).stdout,'note':'free + inactive are reclaimability context, not guaranteed allocatable unified memory'},'conditions':{'warmup_repetitions':1,'measured_repetitions':5,'precision':'float32','seed':101,'max_wall_seconds':180,'max_single_geometry_tensor_bytes':16777216}}
    if args.preflight:
        Path(args.output).write_text(json.dumps(report,indent=2));return
    torch.manual_seed(101); device=resolve_device('mps'); torch.ones(1,device=device);synchronize(device)
    report['environment']=environment_info('mps');start=time.monotonic()
    def measure(name,fn,operations,**metadata):
        if time.monotonic()-start>180: raise TimeoutError('bounded probe wall-time limit')
        values=[]
        for rep in range(6):
            synchronize(device);t=time.perf_counter();result=fn();synchronize(device);dt=time.perf_counter()-t
            if rep: values.append(dt)
            del result
        report['rows'].append(dict(workload=name,seconds=values,mean_seconds=statistics.mean(values),std_seconds=statistics.stdev(values),min_seconds=min(values),max_seconds=max(values),operations_per_repetition=operations,operations_per_second=operations/statistics.mean(values),**metadata))
    for augment in (False,True):
        ds=IndexedDataset(source,records[:1024],transform=build_transforms('cifar100',training=augment))
        for batch in (16,32,64,128):
            loader=make_loader(ds,LoaderConfig(batch_size=batch,shuffle=False,num_workers=0))
            def consume():
                for item in loader: pass
            measure('real_cifar100_dataloader',consume,1024,batch_size=batch,num_workers=0,augmentation=augment,execution='cpu PIL/transforms/collation',images=1024)
        item=next(iter(make_loader(ds,LoaderConfig(batch_size=128,shuffle=False))))
        def transfer(): return item['image'].to(device),item['target'].to(device)
        measure('real_cifar100_transfer',transfer,128,batch_size=128,augmentation=augment,execution='cpu to mps',tensor_bytes=item['image'].nbytes+item['target'].nbytes)
    from src.models import ModelConfig,build_model
    batch=args.training_batch
    assert batch in (16,32,64,128)
    model=build_model(ModelConfig('resnet18',100,32,101)).to(device).train()
    optimizer=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.0005)
    ds=IndexedDataset(source,records[:4*batch],transform=build_transforms('cifar100',training=True))
    loader=make_loader(ds,LoaderConfig(batch_size=batch,shuffle=False,num_workers=0))
    def train_pipeline():
        for item in loader:
            x,y=item['image'].to(device),item['target'].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(x),y)
            loss.backward();optimizer.step()
        return loss
    measure('real_cifar100_resnet18_training_pipeline',train_pipeline,4*batch,batch_size=batch,images=4*batch,batches_per_repetition=4,execution='cpu loader + mps FP32 training',augmentation=True,optimizer='SGD lr=.01 momentum=.9 weight_decay=.0005',model_mode='train',num_workers=0,includes='PIL image construction, random crop/flip, normalize, collation, CPU to MPS, forward, CE, backward, SGD')
    report['pipeline_memory_after']={'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'mps_current_allocated_bytes':torch.mps.current_allocated_memory(),'mps_driver_allocated_bytes':torch.mps.driver_allocated_memory()}
    del model,optimizer,loader,ds
    torch.mps.empty_cache()
    for n in (512,1024,2048):
        d=512;x=torch.nn.functional.normalize(torch.randn(n,d,device=device),dim=1)
        measure('pairwise_cosine_matrix',lambda:x@x.T,n*n,execution='mps',synthetic=True,n=n,embedding_dim=d,output_bytes=4*n*n)
        def neighbors():
            similarity=x@x.T
            similarity.fill_diagonal_(-float('inf'))
            return torch.topk(similarity,5,dim=1)
        measure('dense_exact_nearest_neighbors',neighbors,n*n,execution='mps',synthetic=True,n=n,embedding_dim=d,k=5,includes_pairwise=True)
        del x
    for n in (5000,10000,20000,45000):
        scores=torch.rand(n); scores_mps=scores.to(device)
        measure('sort_scores',lambda:torch.argsort(scores),n,execution='cpu',synthetic=True,n=n)
        measure('select_top_half',lambda:torch.topk(scores,n//2),n,execution='cpu',synthetic=True,n=n)
        measure('select_top_half',lambda:torch.topk(scores_mps,n//2),n,execution='mps',synthetic=True,n=n)
    report['memory']={'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'mps_current_allocated_bytes':torch.mps.current_allocated_memory(),'mps_driver_allocated_bytes':torch.mps.driver_allocated_memory(),'mps_recommended_max_memory_bytes':torch.mps.recommended_max_memory(),'note':'macOS ru_maxrss is bytes, process lifetime peak; MPS observations are end-of-run snapshots, not operation peaks'}
    report['wall_seconds']=time.monotonic()-start
    Path(args.output).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
