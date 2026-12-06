"""Bounded real-image MPS FP32 scratch ResNet18 hardware probe; train/val only.

Each grid case is an isolated child. No test pixels, accuracy, or checkpoints.
Example: .venv/bin/python scripts/benchmark_iwildcam_hardware.py --workers 0
"""
import argparse
import csv
import hashlib
import json
import importlib.metadata
import platform
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def process_memory():
    """macOS ps reports resident KiB; include recursive loader children."""
    output = subprocess.run(['ps', '-axo', 'pid=,ppid=,rss='], check=True,
                            capture_output=True, text=True, timeout=5).stdout
    rows = [tuple(map(int, line.split())) for line in output.splitlines() if line.strip()]
    descendants = {os.getpid()}
    while True:
        extended = descendants | {pid for pid, parent, _ in rows if parent in descendants}
        if extended == descendants:
            break
        descendants = extended
    return {'rss_bytes': next(rss * 1024 for pid, _, rss in rows if pid == os.getpid()),
            'process_tree_rss_bytes': sum(rss * 1024 for pid, _, rss in rows if pid in descendants)}


def run_identity(a, resolution, batch):
    """Reject stale resumes after config, data metadata, code or runtime changes."""
    files = [Path(__file__), ROOT/'src/models/__init__.py', ROOT/'src/data/loading.py',
             ROOT/'src/utils/device.py', ROOT/'requirements.txt', ROOT/'requirements-lock.txt',
             Path(a.data)/'metadata.csv']
    identity = {'resolution':resolution, 'batch_size':batch, 'workers':a.workers,
                'warmups':a.warmups, 'reps':a.reps, 'case_timeout':a.case_timeout,
                'sustained':a.sustained, 'data':str(Path(a.data).resolve()),
                'caps':{'mps_allocator_fraction':.45,'process_tree_rss_bytes':14*1024**3,
                        'hard_timeout_seconds':a.case_timeout,'cooperative_timeout_seconds':a.case_timeout-10},
                'python':sys.version, 'platform':platform.platform(),
                'dependencies':{name:importlib.metadata.version(name) for name in ('torch','torchvision','numpy','pillow')},
                'file_sha256':{str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    return {'config':identity, 'sha256':hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()}


class ProbeDataset:
    def __init__(self, root, split, resolution, count):
        from src.data.loading import build_transforms
        self.root = Path(root)
        with (self.root / 'metadata.csv').open() as f:
            # Excluded rows are never parsed as labels or opened as pixels.
            self.rows = [(i, r['filename'], int(r['y'])) for i, r in enumerate(csv.DictReader(f)) if r['split'] == split]
        random.Random(42).shuffle(self.rows)
        self.rows = self.rows[:count]
        self.transform = build_transforms('iwildcam', resolution, training=split == 'train')
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        from PIL import Image
        _, filename, label = self.rows[i]
        with Image.open(self.root / 'train' / filename) as im:
            x = self.transform(im.convert('RGB'))
        return x, label


def run_case(a):
    import torch
    import torch.nn.functional as F
    from src.models import build_model, ModelConfig
    from src.utils.device import environment_info, resolve_device, seed_everything
    from src.data.loading import _seed_worker
    device = resolve_device('mps')
    seed_everything(42)
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(.45)
    started = time.monotonic()
    def mem():
        return dict(**process_memory(),
                    mps_allocated_bytes=torch.mps.current_allocated_memory(),
                    mps_driver_bytes=torch.mps.driver_allocated_memory())
    def sync():
        torch.mps.synchronize()
    def check():
        if time.monotonic() - started > a.case_timeout - 10:
            raise TimeoutError('Cooperative case deadline')
        if mem()['process_tree_rss_bytes'] > 14 * 1024**3:
            raise MemoryError('14 GiB process-tree RSS guard')
    out = Path(a.output) / f'r{a.resolution}_b{a.batch}{"_sustained" if a.sustained else ""}.json'
    result = dict(status='running', run_identity=run_identity(a,a.resolution,a.batch), resolution=a.resolution, batch_size=a.batch,
                  model='scratch ResNet18 standard ImageNet stem, 182 outputs', precision='float32',
                  invocation=[sys.executable,*sys.argv], optimizer={'name':'SGD','lr':.01,'momentum':.9,'weight_decay':.0005},
                  environment=environment_info(device), seed=42, warmups=a.warmups, measured_repetitions=a.reps,
                  loader={'num_workers':a.workers,'persistent_workers':bool(a.workers),'prefetch_factor':2 if a.workers else None,'pin_memory':False,'drop_last':True,'shuffle':'fixed seeded randomized subset'},
                  stages={}, sources={}, memory_start=mem(),
                  limitations=['Short hardware probe; no convergence or scientific accuracy estimate.',
                    'Current sampled MPS allocator/driver memory is not a true peak.',
                    'E2E includes next(loader), transfer, computation and synchronization, excludes loader startup; startup is recorded separately.',
                    'Device-resident repetitions reuse one real batch; staged timing adds synchronization overhead.',
                    'File cache is uncontrolled; repeated cases may benefit from OS cache.',
                    'Process-tree RSS sums shared pages and can overcount physical memory.'])
    def save():
        out.write_text(json.dumps(result, indent=2))
    def summarize(rows):
        vals = [r['seconds'] for r in rows if not r['warmup']]
        return {'iterations':rows,'mean_seconds':statistics.mean(vals),'median_seconds':statistics.median(vals),
                'stdev_seconds':statistics.stdev(vals) if len(vals)>1 else 0.,
                'samples_per_second':a.batch*len(vals)/sum(vals),
                'total_measured_seconds':sum(vals),'measured_samples':a.batch*len(vals)}
    model = build_model(ModelConfig('resnet18',182,a.resolution,42)).to(device)
    optimizer = torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.0005)
    def train(x,y):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(x),y).backward()
        optimizer.step()
    def val(x,y):
        with torch.no_grad():
            logits=model(x)
            F.cross_entropy(logits,y)
            (logits.argmax(1)==y).sum()
    save()
    for split, fn in [('train',train),('val',val)]:
        if a.sustained and split=='val':
            continue
        model.train(split=='train')
        n=a.warmups+a.reps
        dataset=ProbeDataset(a.data,split,a.resolution,a.batch*n)
        if len(dataset)<a.batch*n:
            raise ValueError('Probe requires enough distinct split images')
        result['sources'][split]={'metadata_rows':[r[0] for r in dataset.rows], 'filenames':[r[1] for r in dataset.rows],
                                  'transform':str(dataset.transform)}
        kwargs=dict(batch_size=a.batch,num_workers=a.workers,drop_last=True,pin_memory=False,
                    generator=torch.Generator().manual_seed(42),worker_init_fn=_seed_worker)
        if a.workers:
            kwargs.update(persistent_workers=True,prefetch_factor=2)
        loader=torch.utils.data.DataLoader(dataset,**kwargs)
        t=time.perf_counter(); it=iter(loader)
        result.setdefault('loader_iterator_startup_seconds',{})[split]=time.perf_counter()-t
        rows=[]
        for rep in range(n):
            check(); sync(); t=time.perf_counter()
            x,y=next(it)
            loaded=time.perf_counter()
            x=x.to(device); y=y.to(device)
            fn(x,y); sync()
            seconds=time.perf_counter()-t
            rows.append({'rep':rep,'warmup':rep<a.warmups,'seconds':seconds,'loader_wait_seconds':loaded-t,'memory':mem()})
            result['stages']['e2e_'+split]=summarize(rows) if rep>=a.warmups else {'iterations':rows}
            save()
        del it,loader,dataset
        result['stages']['e2e_'+split]=summarize(rows)
        print(out.name,'e2e_'+split,round(result['stages']['e2e_'+split]['samples_per_second'],2),flush=True)
        if a.sustained:
            result['rolling_windows']=[{'start_rep':j,'samples_per_second':a.batch*len(rows[j:j+10])/sum(r['seconds'] for r in rows[j:j+10])} for j in range(a.warmups,len(rows),10)]
            continue
        rows=[]
        for rep in range(n):
            check(); sync(); t=time.perf_counter(); fn(x,y); sync()
            rows.append({'rep':rep,'warmup':rep<a.warmups,'seconds':time.perf_counter()-t,'memory':mem()})
        result['stages']['resident_'+split]=summarize(rows)
        if split=='train':
            rows=[]
            for rep in range(n):
                check(); sync(); t=time.perf_counter(); optimizer.zero_grad(set_to_none=True); sync(); t1=time.perf_counter()
                loss=F.cross_entropy(model(x),y); sync(); t2=time.perf_counter()
                loss.backward(); sync(); t3=time.perf_counter()
                optimizer.step(); sync(); t4=time.perf_counter()
                rows.append({'rep':rep,'warmup':rep<a.warmups,'seconds':t4-t,'zero_grad_seconds':t1-t,'forward_loss_seconds':t2-t1,'backward_seconds':t3-t2,'optimizer_seconds':t4-t3,'memory':mem()})
            result['stages']['staged_train']=summarize(rows)
        save()
    result.update(status='completed',elapsed_seconds=time.monotonic()-started,memory_end=mem(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default=str(ROOT/'data/iwildcam-wilds-v2'))
    p.add_argument('--output',default=str(ROOT/'results/iwildcam_hardware/compute'))
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--resolution',type=int,choices=[96,128,160,224])
    p.add_argument('--batch',type=int,choices=[16,32,64,128])
    p.add_argument('--warmups',type=int,default=2)
    p.add_argument('--reps',type=int,default=None,help='Measured repetitions: default 5 for grid, 60 for sustained')
    p.add_argument('--case-timeout',type=int,default=240)
    p.add_argument('--sustained',action='store_true')
    p.add_argument('--child',action='store_true')
    a=p.parse_args()
    a.reps = a.reps if a.reps is not None else (60 if a.sustained else 5)
    if a.reps < 2 or a.warmups < 1 or a.workers < 0 or a.case_timeout < 30:
        p.error('Require reps>=2, warmups>=1, workers>=0 and case-timeout>=30')
    if a.sustained and (a.resolution is None or a.batch is None or a.reps < 30):
        p.error('Sustained probe requires explicit resolution and batch and at least 30 measured repetitions')
    Path(a.output).mkdir(parents=True,exist_ok=True)
    if a.child:
        run_case(a); return
    manifest_path = Path(a.output)/('sustained_manifest.json' if a.sustained else 'grid_manifest.json')
    manifest = {'status':'running','invocation':[sys.executable,*sys.argv], 'cases':[],
                'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest,indent=2))
    save_manifest()
    for r in ([a.resolution] if a.resolution else [96,128,160,224]):
        for b in ([a.batch] if a.batch else [16,32,64,128]):
            out=Path(a.output)/f'r{r}_b{b}{"_sustained" if a.sustained else ""}.json'
            identity = run_identity(a,r,b)
            if out.exists():
                previous = json.loads(out.read_text())
                if previous.get('run_identity') != identity:
                    raise ValueError(f'Resume identity mismatch for {out}; use a new --output directory')
                if previous.get('status') == 'completed':
                    manifest['cases'].append({'resolution':r,'batch_size':b,'path':str(out),'status':'completed','resumed':True})
                    save_manifest()
                    continue
            cmd=[sys.executable,__file__,'--child','--resolution',str(r),'--batch',str(b),'--workers',str(a.workers),'--reps',str(a.reps),'--warmups',str(a.warmups),'--case-timeout',str(a.case_timeout),'--output',a.output,'--data',a.data]
            if a.sustained: cmd.append('--sustained')
            try:
                done=subprocess.run(cmd,env=dict(os.environ,PYTORCH_ENABLE_MPS_FALLBACK='0'),timeout=a.case_timeout,capture_output=True,text=True)
                print(done.stdout,flush=True)
                (out.with_suffix('.log')).write_text(done.stdout+done.stderr)
                if done.returncode:
                    result=json.loads(out.read_text()) if out.exists() else {'run_identity':identity}
                    result.update(status='failed',returncode=done.returncode,error=done.stderr[-5000:]); out.write_text(json.dumps(result,indent=2))
            except subprocess.TimeoutExpired as e:
                result=json.loads(out.read_text()) if out.exists() else {'run_identity':identity}
                result.update(status='timeout',timeout_seconds=a.case_timeout); out.write_text(json.dumps(result,indent=2))
            status = json.loads(out.read_text())['status']
            manifest['cases'].append({'resolution':r,'batch_size':b,'path':str(out),'status':status,'resumed':False})
            save_manifest()
    failures = [case for case in manifest['cases'] if case['status'] != 'completed']
    manifest.update(status='failed' if failures else 'completed',failed_cases=len(failures),finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save_manifest()
    if failures:
        print(f'{len(failures)} benchmark case(s) failed; see {manifest_path}',file=sys.stderr)
        raise SystemExit(1)

if __name__=='__main__':
    main()
