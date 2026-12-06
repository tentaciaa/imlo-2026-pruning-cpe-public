"""Sequential supervisor for the approved iWildCam 14-fit campaign."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/iwildcam_main'
WORKER = ROOT / 'scripts/iwildcam_main_worker.py'
BUDGET = 24 * 3600
RESERVE = 120
MIN_DISK = 10 * 1024**3
ORDER = [('full', 302), ('random25', 302), ('orderdp25', 302),
         ('orderdp25', 303), ('random25', 303), ('full', 303),
         ('random50', 302), ('orderdp50', 302), ('orderdp50', 303), ('random50', 303),
         ('infobatch50', 302), ('infobatch50', 303), ('repb40', 303), ('repb40', 302)]
ARM_MINUTES = dict(full=94.3, random25=73.1, random50=51.9, orderdp25=74.1,
                   orderdp50=52.9, infobatch50=80.2, repb40=79.6)
PROTOCOL = """# Frozen iWildCam main pruning comparison

All 129,809 official training images are eligible. All models use the standard-stem scratch
ResNet18 (182 outputs), FP32, MPS, 128 pixels, batch 128, four CPU threads, zero
loader workers, paired augmentation and the pilot's deterministic validation transforms.
SGD lr 0.1, momentum 0.9, weight decay 0.0005, constant learning rate, ten epochs.
For each paired seed block, use the same shuffled order of the entire eligible split
and identical initialization. Training and selection seeds differ by 100.
Frozen run order and hardware-time proxies are in frozen_config.json.

Full processes all examples. Random uses a fixed 75% or 50% subset. OrderDP uses a
0.8 candidate fraction and a 0.9375 or 0.625 top fraction. InfoBatch uses the 0.50
easy prune setting and delta 0.875. RePB uses the 0.40 prune setting and windows of
128. Nominal parameters and observed fractions will be reported separately. No extra
scoring model is trained. Each arm runs in a separate process. Both validation splits
are evaluated every epoch, after 49,152 presentations and at the first batch boundary
at or after 29 minutes for the 30-minute availability ceiling. No official test evaluation.
All time comparisons use already available complete metrics, without interpolation.
The primary endpoint is epoch ten. Incomplete fits remain incomplete.

Predefined practical acceptance against the same-seed Full terminal model: OOD
Top-1 loss <= 1 percentage point, fixed-182 Macro F1 and Macro Recall losses each
<= 0.10 points, and inclusive end-to-end time saving >= 10%. Time-to-target uses
each seed's Full terminal OOD accuracy minus one point. Report first crossing and
two consecutive observations separately. Retain seed-specific results, missing
attainments and matched-budget slack; two seeds do not establish equivalence.

Record per-sample ID/OOD predictions, processed training IDs, selection, visits,
returns, camera/sequence and train-only near-pair coverage. Rare means <=10 examples
in official training data. Record gradients, weights and batch tails. Flag a more than
twofold epoch OOD cross-entropy increase together with a >=10-point Top-1 fall.
Preserve endpoints and distinguish observations from causal hypotheses.

First execution creates an immutable 24h wall-clock deadline, including failures and
interruptions. The final two minutes are reserved for checkpointing. Host pressure,
worker RSS, disk and in-process MPS memory are sampled. A strict child lock
prevents overlapping MPS workers after supervisor interruption. Stop on critical
memory pressure or insufficient disk space. Retain atomic resumable state and
all completed artifacts. No other scientific phases are part of this campaign.
"""


def dump(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text())


def frozen(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f'Frozen identity differs: {path}')
    else:
        dump(path, value)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    frozen(out/'frozen_config.json', dict(
        runs=[dict(arm=arm, seed=seed, selection_seed=seed+100,
                   estimated_minutes=ARM_MINUTES[arm]) for arm, seed in ORDER],
        n_train=129809, n_val=14961, n_id_val=7314, outputs=182, resolution=128,
        architecture='resnet18', precision='float32', backend='mps', batch=128,
        epochs=10, max_seconds=BUDGET, cooperative_seconds=RESERVE,
        disk_guard_bytes=MIN_DISK, model_initialization='scratch',
        lr=.1, momentum=.9, weight_decay=.0005, workers=0, cpu_threads=4))
    proto = out/'PROTOCOL.md'
    if proto.exists() and proto.read_text() != PROTOCOL:
        raise RuntimeError('Frozen protocol differs')
    if not proto.exists():
        proto.write_text(PROTOCOL)
    files = [Path(__file__), WORKER, ROOT/'data/iwildcam-wilds-v2/metadata.csv',
             ROOT/'requirements-lock.txt', *sorted((ROOT/'src').rglob('*.py'))]
    frozen(out/'source_hashes.json', {str(p.relative_to(ROOT)):digest(p) for p in files})
    frozen(out/'versions.json', dict(python=sys.version, packages={
        name:importlib.metadata.version(name) for name in ('torch','torchvision','pillow','numpy')}))


def budget(out):
    path = out/'budget.json'
    if not path.exists():
        now = time.time()
        dump(path, dict(cap_seconds=BUDGET, start_unix=now, deadline_unix=now+BUDGET))
    receipt = read(path)
    if receipt['cap_seconds'] != BUDGET or abs(receipt['deadline_unix']-receipt['start_unix']-BUDGET)>.001:
        raise RuntimeError('Corrupt budget')
    return receipt


@contextmanager
def locked(out):
    with (out/'execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield lock.fileno()


def log_event(path, **event):
    with path.open('a') as out:
        out.write(json.dumps(dict(unix=time.time(), **event), allow_nan=False)+'\n')


def number_command(cmd):
    try:
        return int(subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=2).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def sample(pid):
    rss_kib = number_command(['/bin/ps','-o','rss=','-p',str(pid)])
    pressure = number_command(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level'])
    return dict(process_rss_bytes=None if rss_kib is None else rss_kib*1024,
                memory_pressure_level=pressure, disk_free_bytes=shutil.disk_usage(OUTPUT).free)


def stop_reason(resource):
    if resource['disk_free_bytes'] < MIN_DISK:
        return 'low_disk'
    if resource['memory_pressure_level'] in (4,):
        return 'critical_system_memory_pressure'
    return None


def prior_attempts(path):
    if not path.exists():
        return []
    attempts = read(path)
    # A supervisor can be forcibly terminated. Charge all time through the most recent
    # durable heartbeat and distinguish this lower bound from a clean exit receipt.
    for rec in attempts:
        if rec.get('status') == 'running':
            rec['status'] = 'interrupted_last_observed'
            rec['active_wall_lower_bound'] = True
    return attempts


def run_supervisor(out, lock_fd):
    clock = budget(out)
    freeze(out)
    hard = clock['deadline_unix']
    mono_end = time.monotonic()+max(0, hard-time.time())
    def remaining():
        return max(0., min(hard-time.time(), mono_end-time.monotonic()))
    stop = out/'stop.requested'
    attempts_path = out/'attempt_receipts.json'
    attempts = prior_attempts(attempts_path)
    dump(attempts_path, attempts)
    signals = []
    def request_stop(sig, frame):
        signals.append(signal.Signals(sig).name)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    rows = []
    def rows_now():
        values = []
        for arm, seed in ORDER:
            matches = [r for r in attempts if r['arm']==arm and r['seed']==seed]
            path = out/f'seed{seed}'/arm/'result.json'
            status = 'completed' if path.exists() and read(path).get('status')=='completed' else (matches[-1]['status'] if matches else 'pending')
            values.append(dict(arm=arm,seed=seed,status=status,
                               attempt_seconds=sum(r['active_seconds'] for r in matches)))
        return values
    def publish(state):
        nonlocal rows
        rows = rows_now()
        done = [r for r in rows if r['status']=='completed']
        scale = (sum(r['attempt_seconds'] for r in done)/sum(60*ARM_MINUTES[r['arm']] for r in done)) if done else 1.
        eta = sum(max(0.,scale*60*ARM_MINUTES[r['arm']]-r['attempt_seconds']) for r in rows if r['status']!='completed')
        dump(out/'campaign_status.json', dict(status=state,unix=time.time(),runs=rows,
             elapsed_seconds=time.time()-clock['start_unix'], remaining_seconds=remaining(),
             estimate_remaining_work_seconds=eta, supervisor_pid=os.getpid()))
    publish('starting')
    if stop.exists():
        raise RuntimeError(f'Pending stop request: {stop.read_text()}')
    for position,(arm,seed) in enumerate(ORDER):
        if rows[position]['status']=='completed':
            continue
        if remaining()<=RESERVE or signals:
            break
        reason = stop_reason(sample(os.getpid()))
        if reason:
            publish(reason)
            return 75
        started = time.time()
        rec = dict(arm=arm,seed=seed,start_unix=started,active_seconds=0.,status='running')
        prior = rows[position]['attempt_seconds']
        attempts.append(rec)
        dump(attempts_path,attempts)
        env = dict(os.environ,PYTORCH_ENABLE_MPS_FALLBACK='0',PYTHONHASHSEED=str(seed),
                   MAIN_PRIOR_SECONDS=str(prior),MAIN_START_UNIX=str(started),
                   MAIN_SUPERVISOR_PID=str(os.getpid()),PYTHONUNBUFFERED='1')
        cmd=[sys.executable,str(WORKER),'--arm',arm,'--seed',str(seed),'--output',str(out),'--deadline',str(hard)]
        with (out/'execution.log').open('a', buffering=1) as lf:
            lf.write(f"\nStarting {arm} seed={seed} unix={started}\n")
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=lf,stderr=subprocess.STDOUT,
                                  start_new_session=True,pass_fds=(lock_fd,))
            rec['pid']=proc.pid
            log_event(out/'attempts.jsonl',event='start',arm=arm,seed=seed,pid=proc.pid)
            next_sample=0.
            try:
                while proc.poll() is None:
                    now = time.monotonic()
                    if remaining()<=0:
                        os.killpg(proc.pid, signal.SIGKILL)
                        break
                    if signals or remaining()<=RESERVE:
                        reason = signals[-1] if signals else 'cumulative_deadline'
                    if now>=next_sample:
                        res=sample(proc.pid)
                        log_event(out/'resource.jsonl',arm=arm,seed=seed,pid=proc.pid,**res)
                        reason=reason or stop_reason(res)
                        next_sample=now+60
                    if reason and not stop.exists():
                        stop.write_text(reason)
                    rec['active_seconds']=time.time()-started
                    rec['last_observed_unix']=time.time()
                    dump(attempts_path,attempts)
                    publish('running' if not reason else 'stopping')
                    try:
                        proc.wait(timeout=min(15.,max(.001,remaining())))
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            rec.update(status='exited' if proc.returncode==0 else 'stopped' if proc.returncode==75 else 'failed',
                       active_seconds=time.time()-started,exitcode=proc.returncode,finished_unix=time.time())
            dump(attempts_path,attempts)
            log_event(out/'attempts.jsonl',event='end',arm=arm,seed=seed,pid=proc.pid,
                      exitcode=proc.returncode,active_seconds=rec['active_seconds'])
            publish('between_arms')
            if proc.returncode or rows[position]['status']!='completed':
                publish('time_limit' if remaining()<=RESERVE else rec['status'])
                return proc.returncode or 1
    complete=all(r['status']=='completed' for r in rows)
    publish('completed' if complete else 'time_limit' if remaining()<=RESERVE else 'interrupted')
    return 0 if complete else 75


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true',help='Freeze and verify configuration without starting campaign clock or worker')
    args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with locked(OUTPUT) as fd:
        if args.preflight:
            freeze(OUTPUT)
            print('Frozen preflight complete',flush=True)
            return 0
        return run_supervisor(OUTPUT,fd)


if __name__=='__main__':
    raise SystemExit(main())
