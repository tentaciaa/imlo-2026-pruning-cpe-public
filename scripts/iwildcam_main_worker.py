"""One supervised, resumable, FP32 MPS iWildCam main-comparison run."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import signal
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F

from src.data.iwildcam import IWildCamDataset
from src.data.loading import IndexedDataset, LoaderConfig, build_transforms, make_loader
from src.evaluation import classification_metrics
from src.models import ModelConfig, build_model
from src.selectors import SelectionResult
from src.strategies import StaticStrategy
from src.strategies.infobatch import InfoBatchStrategy
from src.strategies.repb import RePBStrategy
from src.strategies.orderdp import OrderDPStrategy
from src.training import StepObservation, _restore_rng, _rng_state, load_checkpoint, save_checkpoint, weighted_loss
from src.utils.device import environment_info, resolve_device

ARMS = ('full', 'random25', 'random50', 'orderdp25', 'orderdp50', 'infobatch50', 'repb40')
EVAL_COUNTS = {'val': 14961, 'id_val': 7314}
N = 129809
B = 128
STOP_REQUESTED = False


def atomic_json(path, value):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, allow_nan=False, separators=(',', ':'))
    os.replace(temp, path)


def append(stream, record):
    stream.write(json.dumps(record, allow_nan=False, separators=(',', ':')).encode() + b'\n')
    stream.flush()


def recover_stream(path, offset):
    stream = path.open('a+b')
    if stream.tell() < offset:
        stream.close()
        raise RuntimeError(f'Committed records missing: {path}')
    stream.truncate(offset)
    stream.seek(offset)
    return stream


def policy(arm, ids, sel_seed):
    if arm == 'full':
        return StaticStrategy(SelectionResult(ids))
    if arm.startswith('random'):
        keep = .75 if arm == 'random25' else .5
        subset = np.random.RandomState(sel_seed).choice(len(ids), int(len(ids)*keep), replace=False)
        return StaticStrategy(SelectionResult(tuple(ids[i] for i in subset)))
    if arm.startswith('orderdp'):
        return OrderDPStrategy(ids, .8, .9375 if arm == 'orderdp25' else .625, sel_seed)
    if arm == 'infobatch50':
        return InfoBatchStrategy(ids, 10, sel_seed, .5, .875)
    if arm == 'repb40':
        return RePBStrategy(ids, 10, sel_seed, .4, 128)
    raise ValueError(arm)


class PairedImages:
    def __init__(self, dataset, seed, epoch):
        self.dataset, self.seed, self.epoch = dataset, seed, epoch

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        sid = self.dataset.records[self.dataset.indices[i]].sample_id
        key = hashlib.sha256(f'{self.seed}:{self.epoch}:{sid}'.encode()).digest()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int.from_bytes(key[:8], 'big') % 2**32)
            return self.dataset[i]


def epoch_order(count, seed, epoch):
    # Match the zero-worker shuffled DataLoader: iterator base seed, then RandomSampler.
    gen = torch.Generator().manual_seed(seed + epoch)
    torch.empty((), dtype=torch.int64).random_(generator=gen)
    return torch.randperm(count, generator=gen).tolist()


def get_eval_dataset(data, split):
    if split not in EVAL_COUNTS:
        raise PermissionError('Only the two official validation splits are eligible')
    source = IWildCamDataset(data, split)
    if len(source) != EVAL_COUNTS[split]:
        raise ValueError(f'Wrong validation size: {split}')
    return IndexedDataset(source, source.records(), transform=build_transforms('iwildcam', 128))


class CooperativeStop(Exception):
    pass


class Worker:
    def __init__(self, args):
        self.args = args
        self.directory = args.output / f'seed{args.seed}' / args.arm
        self.directory.mkdir(parents=True, exist_ok=True)
        self.eval_dir = self.directory / 'evaluations'
        self.eval_dir.mkdir(exist_ok=True)
        self.checkpoint_path = self.directory / 'checkpoint.pt'
        self.started = time.monotonic()
        self.pre_start = float(os.environ['MAIN_PRIOR_SECONDS']) + max(0, time.time() - float(os.environ['MAIN_START_UNIX']))
        self.stages = defaultdict(float)
        seed = args.seed
        sel_seed = seed + 100
        self.device = resolve_device('mps')
        torch.set_default_dtype(torch.float32)
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.mps.set_per_process_memory_fraction(.45)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        data = ROOT / 'data/iwildcam-wilds-v2'
        self.source = IWildCamDataset(data, 'train')
        self.lookup = {r.sample_id: r for r in self.source.records()}
        if len(self.lookup) != N or set(self.source.targets) != set(range(182)):
            raise ValueError('Incorrect official training cohort')
        ordered_ids = list(self.lookup)
        random.Random(sel_seed).shuffle(ordered_ids)
        ids = tuple(ordered_ids)
        self.eval_loaders = {
            k: make_loader(get_eval_dataset(data, k), LoaderConfig(batch_size=B, shuffle=False, seed=seed))
            for k in EVAL_COUNTS
        }
        self.transform = build_transforms('iwildcam', 128, training=True)
        self.model = build_model(ModelConfig('resnet18', 182, 128, seed))
        initial = hashlib.sha256()
        for v in self.model.state_dict().values():
            initial.update(v.numpy().tobytes())
        self.identity = dict(seed=seed, selection_seed=sel_seed, arm=args.arm,
                             pool_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                             initialization_sha256=initial.hexdigest())
        self.model.to(self.device)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
        with self.measure('selection'):
            self.strategy = policy(args.arm, ids, sel_seed)
        self.best_loss = float('inf')
        self.best_state = None
        self.state = dict(epoch=0, cursor=0, steps=0, samples=0, evaluated=[], instability_flags=[])
        self.offsets = {'processed_batches.jsonl': 0, 'events.jsonl': 0}
        if self.checkpoint_path.exists():
            ck = load_checkpoint(self.checkpoint_path, trusted=True)
            if ck['identity'] != self.identity:
                raise RuntimeError('Resume identity mismatch')
            self.model.load_state_dict(ck['model'])
            self.optimizer.load_state_dict(ck['optimizer'])
            self.strategy.load_state_dict(ck['policy'])
            self.state, self.offsets = ck['state'], ck['offsets']
            self.best_loss, self.best_state = ck['best_loss'], ck['best_state']
            for key, value in ck['stages'].items():
                self.stages[key] += value
            _restore_rng(ck['rng'])
            del ck
        self.streams = {k: recover_stream(self.directory/k, v) for k, v in self.offsets.items()}
        self.last_mem = -float('inf')
        atomic_json(self.directory/'configuration.json', dict(**self.identity, device='mps', precision='float32',
                    official_validation=EVAL_COUNTS, epochs=10, batch_size=B, resolution=128,
                    environment=environment_info(self.device)))
        ref = self.directory.parent/'paired_identity.json'
        shared = {k:self.identity[k] for k in ('pool_sha256','initialization_sha256','seed','selection_seed')}
        if ref.exists() and json.loads(ref.read_text()) != shared:
            raise RuntimeError('Initialization or pool differs from paired arm')
        if not ref.exists():
            atomic_json(ref, shared)

    @contextmanager
    def measure(self, stage, *, gpu=False):
        t = time.monotonic()
        try:
            yield
        finally:
            if gpu:
                torch.mps.synchronize()
            self.stages[stage] += time.monotonic() - t

    def wall(self):
        return self.pre_start + time.monotonic() - self.started

    def guard(self):
        if (STOP_REQUESTED or time.time() >= self.args.deadline - 120 or
                (self.args.output/'stop.requested').exists() or
                os.getppid() != int(os.environ['MAIN_SUPERVISOR_PID'])):
            raise CooperativeStop()

    def progress(self, force=False):
        if not force and time.monotonic() - self.last_mem < 55:
            return
        self.last_mem = time.monotonic()
        record = dict(unix=time.time(), epoch=self.state['epoch'], cursor=self.state['cursor'],
                      steps=self.state['steps'], samples=self.state['samples'], wall_seconds=self.wall(),
                      mps_allocated_bytes=torch.mps.current_allocated_memory(),
                      mps_driver_bytes=torch.mps.driver_allocated_memory(),
                      max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with (self.directory/'memory.jsonl').open('ab') as f:
            append(f, record)
        atomic_json(self.directory/'progress.json', record)

    def checkpoint(self):
        with self.measure('checkpoint'):
            for stream in self.streams.values():
                stream.flush()
                os.fsync(stream.fileno())
            save_checkpoint(self.checkpoint_path, dict(
                identity=self.identity, model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                rng=_rng_state(), policy=self.strategy.state_dict(), state=self.state,
                offsets={k:s.tell() for k,s in self.streams.items()}, stages=dict(self.stages),
                best_loss=self.best_loss, best_state=self.best_state))
        self.progress(force=True)

    def epoch_loader(self):
        epoch = self.state['epoch']
        with self.measure('selection'):
            selection = self.strategy.refresh(SimpleNamespace(epoch=epoch))
            ids = selection.sample_ids
            if len(set(ids)) != len(ids) or not set(ids).issubset(self.lookup):
                raise RuntimeError('Invalid selected membership')
            ds = IndexedDataset(self.source, [self.lookup[s] for s in ids],
                                transform=self.transform, weights=selection.weights)
            sampler = epoch_order(len(ids), self.args.seed, epoch)[self.state['cursor']:]
        with self.measure('recording'):
            atomic_json(self.directory/f'epoch_{epoch+1}_selection.json', dict(
                sample_ids=ids, weights=selection.weights, count=len(ids), metadata=selection.metadata))
        ds = PairedImages(ds, self.args.seed, epoch)
        return len(ds), iter(make_loader(ds, LoaderConfig(batch_size=B, shuffle=False,
                    seed=self.args.seed+epoch), sampler=sampler))

    def step(self, batch, last):
        with self.measure('transfer', gpu=True):
            x = batch['image'].to(self.device)
            y = batch['target'].to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        with self.measure('forward', gpu=True):
            raw = F.cross_entropy(self.model(x), y, reduction='none')
            loss = weighted_loss(raw, batch.get('weight'))
        with self.measure('observation'):
            values = raw.detach().cpu()
            objective = loss.item()
            if not np.isfinite(objective):
                raise FloatingPointError('Nonfinite training objective')
        with self.measure('backward', gpu=True):
            loss.backward()
        with self.measure('diagnostics', gpu=True):
            grads = [p.grad.detach() for p in self.model.parameters() if p.grad is not None]
            norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads])).item()
            if not np.isfinite(norm):
                raise FloatingPointError('Nonfinite gradient norm')
        with self.measure('optimizer', gpu=True):
            self.optimizer.step()
        ids = tuple(batch['sample_id'])
        st = self.state
        st['steps'] += 1
        st['samples'] += len(ids)
        st['cursor'] += len(ids)
        with self.measure('observation'):
            self.strategy.observe(StepObservation(ids, st['steps'], objective, losses=values))
        with self.measure('recording'):
            weights = batch.get('weight')
            rec = dict(epoch=st['epoch']+1, step=st['steps'], sample_ids=ids,
                       losses=values.tolist(), mean_loss=objective, grad_norm=norm,
                       weight_min=weights.min().item() if weights is not None else 1.,
                       weight_max=weights.max().item() if weights is not None else 1.)
            if last:
                rec['last_batch_weights'] = weights.tolist() if weights is not None else [1.]*len(ids)
            append(self.streams['processed_batches.jsonl'], rec)

    @torch.no_grad()
    def validate(self, tag):
        if tag in self.state['evaluated']:
            return
        self.model.eval()
        scores = {}
        for split, loader in self.eval_loaders.items():
            logits, targets, ids = [], [], []
            iterator = iter(loader)
            for _ in range(len(loader)):
                self.guard()
                self.progress()
                with self.measure('validation_loading'):
                    batch = next(iterator)
                with self.measure('validation_inference', gpu=True):
                    logits.append(self.model(batch['image'].to(self.device)).cpu().numpy())
                targets.append(batch['target'].numpy())
                ids.extend(batch['sample_id'])
            with self.measure('validation_metrics'):
                z, y = np.concatenate(logits), np.concatenate(targets)
                metrics = classification_metrics(z, y, sample_ids=ids)
                shifted = z.astype(np.float64) - z.max(axis=1,keepdims=True)
                ce = np.log(np.exp(shifted).sum(1)) - shifted[np.arange(len(y)),y]
                scores[split] = {k:metrics[k] for k in ('top1_accuracy','cross_entropy','macro_f1','macro_recall')}
            with self.measure('recording'):
                filename = self.eval_dir/f'{tag}_{split}.npz'
                tmp = filename.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.savez_compressed(f,sample_ids=np.array(ids),targets=y,predictions=z.argmax(1),losses=ce)
                os.replace(tmp,filename)
                atomic_json(self.eval_dir/f'{tag}_{split}.json',metrics)
        self.model.train()
        st = self.state
        if tag.startswith('epoch_'):
            previous = st.get('last_epoch_ood')
            if previous and scores['val']['cross_entropy'] > 2*previous['cross_entropy'] and previous['top1_accuracy']-scores['val']['top1_accuracy'] >= .1:
                st['instability_flags'].append(tag)
            st['last_epoch_ood'] = scores['val']
            if scores['val']['cross_entropy'] < self.best_loss:
                self.best_loss = scores['val']['cross_entropy']
                self.best_state = {k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
        st['evaluated'].append(tag)
        append(self.streams['events.jsonl'], dict(tag=tag, epoch=st['epoch']+1, steps=st['steps'], samples=st['samples'],
               available_seconds=self.wall(), scores=scores))
        print('evaluated', self.args.arm, self.args.seed, tag, st['steps'], scores,flush=True)

    def milestones(self):
        st = self.state
        tags = []
        if st['samples'] == 49152 and 'sample_49152' not in st['evaluated']:
            tags.append('sample_49152')
        if self.wall() >= 29*60 and 'time_30m' not in st['evaluated']:
            tags.append('time_30m')
        for tag in tags:
            self.validate(tag)
            self.checkpoint()

    def train(self):
        st = self.state
        if not self.checkpoint_path.exists():
            self.checkpoint()
        try:
            while st['epoch'] < 10:
                count, loader = self.epoch_loader()
                self.model.train()
                while st['cursor'] < count:
                    self.guard()
                    self.milestones()
                    with self.measure('data_loading'):
                        batch = next(loader)
                    self.step(batch, st['cursor']+len(batch['sample_id']) == count)
                    self.progress()
                    if st['steps'] % 256 == 0:
                        self.checkpoint()
                self.milestones()
                self.validate(f"epoch_{st['epoch']+1}")
                st.update(epoch=st['epoch']+1, cursor=0)
                self.checkpoint()
        except CooperativeStop:
            self.checkpoint()
            return 75
        finally:
            for stream in self.streams.values():
                stream.close()
        out = dict(status='completed', samples=st['samples'], steps=st['steps'], epoch=st['epoch'],
                   wall_seconds=self.wall(), stage_seconds=dict(self.stages), **self.identity,
                   instability_flags=st['instability_flags'], checkpoint='checkpoint.pt')
        atomic_json(self.directory/'result.json', out)
        return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=[302,303], required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    if os.environ.get('MAIN_SUPERVISOR_PID') != str(os.getppid()):
        raise RuntimeError('This worker requires the supervised campaign command')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise RuntimeError('Set MPS fallback to 0 before starting the interpreter')
    def stop(signum, frame):
        global STOP_REQUESTED
        STOP_REQUESTED = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return Worker(args).train()


if __name__ == '__main__':
    sys.exit(main())
