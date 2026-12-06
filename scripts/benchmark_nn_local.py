"""Bounded NN hardware probes using the project's models, transforms and ledger.

Run from the repository root. No acquisition, test access or scientific training.
Each case runs in a supervised subprocess; JSON retains every timed repetition.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_case(args):
    import pickle
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from src.models import build_model, ModelConfig
    from src.data.loading import build_transforms
    from src.compute import CostLedger, memory_snapshot
    from src.utils.device import resolve_device, seed_everything, environment_info

    start = time.monotonic()
    device = resolve_device('mps')
    seed_everything(42)
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(0.25)
    b = args.batch
    if args.resolution == 32:
        manifest = json.loads((ROOT / 'data/manifests/cifar100.json').read_text())
        records = {r['sample_id']: r for r in manifest['records']}
        ids = manifest['splits']['train'][:b]
        selected = [records[i] for i in ids]
        assert all(r['source_split'] == 'train' for r in selected)
        with (ROOT / 'data/cifar-100-python/train').open('rb') as f:
            source = pickle.load(f, encoding='bytes')
        transform = build_transforms('cifar100', 32, training=False)
        images = []
        for r in selected:
            idx = r['original_index']
            assert source[b'fine_labels'][idx] == r['target']
            arr = source[b'data'][idx].reshape(3, 32, 32).transpose(1, 2, 0)
            images.append(transform(Image.fromarray(arr)))
        x = torch.stack(images).to(device)
        y = torch.tensor([r['target'] for r in selected], device=device)
        del source, manifest, records, images
        data_source = 'Real CIFAR-100 eligible training images; deterministic normalized device-resident batch; no augmentation, loading or transfer in stage timings'
    else:
        ids = []
        x = torch.randn(b, 3, args.resolution, args.resolution, device=device)
        y = torch.randint(365, (b,), device=device)
        data_source = 'Synthetic resident FP32 images and labels; NOT Places365 data or loader throughput'
    classes = 100 if args.resolution == 32 else 365
    model = build_model(ModelConfig(args.model, classes, args.resolution, 42)).to(device)
    assert next(model.parameters()).device.type == x.device.type == 'mps'
    head = model.fc if args.model == 'resnet18' else model[-1]
    optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, weight_decay=5e-4)
    ledger = CostLedger('mps')
    result = dict(status='running', model=args.model, batch_size=b, resolution=args.resolution,
                  classes=classes, precision='float32', device='mps', data_source=data_source,
                  sample_ids=ids, environment=environment_info(device), parameter_count=sum(p.numel() for p in model.parameters()),
                  optimizer='SGD lr=.01 momentum=.9 weight_decay=.0005', warmups=2, measured_repetitions=5,
                  process_wall_limit_seconds=150, cooperative_wall_limit_seconds=120,
                  rss_limit_bytes=8*1024**3, mps_allocator_fraction=.25, stages={})
    captured = []
    def check():
        if time.monotonic() - start > 120:
            raise TimeoutError('Cooperative wall limit')
        mem = memory_snapshot('mps')
        if max(mem['peak_process_rss_bytes'], mem['backend_driver_allocated_bytes']) > 8*1024**3:
            raise MemoryError('8 GiB observed memory guard')
    def forward():
        with torch.no_grad():
            model(x)
    def train():
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        optimizer.step()
    def embedding():
        captured.clear()
        with torch.no_grad():
            model(x)
        captured.clear()
    def last_layer():
        captured.clear()
        with torch.no_grad():
            logits = model(x)
            residual = logits.softmax(-1) - F.one_hot(y, classes).float()
            grad_w = residual.unsqueeze(2) * captured[0].unsqueeze(1)
            grad_b = residual
            assert grad_w.device.type == grad_b.device.type == 'mps'
        captured.clear()
    def exact():
        for j in range(min(2, b)):
            grads = torch.autograd.grad(F.cross_entropy(model(x[j:j+1]), y[j:j+1]), tuple(model.parameters()))
            assert all(g.device.type == 'mps' for g in grads)
            del grads
    tasks = [('forward', 'forward', forward), ('training', 'final_training', train),
             ('backward', 'backward', None), ('embedding', 'embedding_extraction', embedding),
             ('last_layer_gradients', 'per_example_gradients', last_layer)]
    if args.batch == 16 and args.resolution == 32:
        tasks.append(('exact_per_example_gradients', 'per_example_gradients', exact))
    for name, stage, fn in tasks:
        model.train(name in {'training', 'backward'})
        hook = head.register_forward_pre_hook(lambda module, inp: captured.append(inp[0].detach())) if name in {'embedding', 'last_layer_gradients'} else None
        values = []
        try:
            for rep in range(7):
                check()
                if name == 'backward':
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(x), y)
                with ledger.measure(stage):
                    if name == 'backward':
                        loss.backward()
                    else:
                        fn()
                if name == 'backward':
                    del loss
                if rep >= 2:
                    count = min(2, b) if name == 'exact_per_example_gradients' else b
                    values.append(dict(seconds=ledger.records[-1].wall_seconds, samples=count, memory=memory_snapshot('mps')))
        finally:
            if hook:
                hook.remove()
        times = [v['seconds'] for v in values]
        result['stages'][name] = dict(repetitions=values, mean_seconds=statistics.mean(times),
            median_seconds=statistics.median(times), stdev_seconds=statistics.stdev(times),
            min_seconds=min(times), max_seconds=max(times), samples_per_second=count/statistics.mean(times),
            mode='train' if name in {'training', 'backward'} else 'eval')
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(name, result['stages'][name]['samples_per_second'], flush=True)
    result.update(status='completed', elapsed_seconds=time.monotonic()-start, final_memory=memory_snapshot('mps'), ledger=ledger.to_dict())
    result['limitations'] = ['MPS memory readings are post-operation current/driver bytes, not backend peak.',
        'Process RSS is lifetime high water. Repeated tiny batches exclude epochs, loader, augmentation, transfers, validation and checkpointing.',
        'Exact gradients use serial eval-mode single examples, two per repetition, discarded without norm reduction or storage.',
        'Last-layer gradients include forward and materialized exact linear-head weight/bias CE gradients; no backbone backward.',
        'Embedding includes classifier forward and hook capture; no CPU export. Backward uses train mode and excludes prepared forward/loss/zero_grad.',
        'Stage cases share short benchmark optimizer updates; no scientific accuracy or convergence claim.']
    Path(args.output).write_text(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['resnet18', 'lightweight_cnn'], required=True)
    p.add_argument('--batch', type=int, choices=[16, 32, 64, 128], required=True)
    p.add_argument('--resolution', type=int, choices=[32, 224], default=32)
    p.add_argument('--output', required=True)
    p.add_argument('--child', action='store_true')
    args = p.parse_args()
    if args.child:
        run_case(args)
        return
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    child = subprocess.Popen([sys.executable, __file__, *sys.argv[1:], '--child'], env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0'))
    start = time.monotonic()
    while child.poll() is None:
        if time.monotonic()-start > 150:
            child.kill(); child.wait(); raise TimeoutError('Independent 150-second child deadline')
        rss = subprocess.run(['ps', '-o', 'rss=', '-p', str(child.pid)], capture_output=True, text=True).stdout.strip()
        if rss and int(rss)*1024 > 8*1024**3:
            child.kill(); child.wait(); raise MemoryError('Independent 8-GiB RSS guard')
        time.sleep(.5)
    if child.returncode:
        raise SystemExit(child.returncode)


if __name__ == '__main__':
    main()
