"""Guard both phases, record all attempted active wall time, never reset a budget."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from budget import OUT, CAP, PATH, load, switch, totals, write

ROOT=OUT.parents[2]
ORDER=[(511,'fixed'),(511,'refreshed'),(511,'orderdp'),(512,'orderdp'),(512,'refreshed'),(512,'fixed')]


def immutable(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f'Frozen evidence mismatch at {path}')
    else:
        write(path,value)


def freeze(phase):
    paths=[OUT/n for n in ('PREREGISTRATION.md','evidence.json','allocation.json','budget.py','build_allocation.py',
                            'run_controls.py','control_worker.py')]
    paths += [ROOT/'results/iwildcam_pilot/pool/pool.json',ROOT/'scripts/iwildcam_main_worker.py',
              ROOT/'scripts/run_iwildcam_pilot.py', *sorted((ROOT/'src').rglob('*.py'))]
    h={}
    for p in paths:
        with p.open('rb') as f: h[str(p.relative_to(ROOT))]=hashlib.file_digest(f,'sha256').hexdigest()
    immutable(OUT/'frozen_control_sources.json',h)
    if phase=='diagnostics':
        p=OUT/'branch_worker.py'
        immutable(OUT/'frozen_diagnostic_source.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest()})


def arm_directory(seed, arm):
    return OUT/'controls'/f'seed{seed}'/arm


def launch(phase, args, receipt, label, lock_fd):
    before=totals()
    if min(CAP[phase]-before[phase],4500-sum(before.values()))<5:
        raise RuntimeError('Insufficient remaining phase time')
    switch(phase,label)
    # Diagnostics never switch back into controls. For controls, the independent
    # monitor recomputes BOTH phase clocks across the nested checkpoint charges.
    deadline=time.time()+min(CAP[phase]-before[phase],4500-sum(before.values()))
    env=dict(os.environ,PYTHONHASHSEED='0',PYTORCH_ENABLE_MPS_FALLBACK='0',PYTHONDONTWRITEBYTECODE='1',
             TARGETED_DEADLINE=str(deadline),TARGETED_PARENT=str(os.getpid()))
    proc=None
    status='failed'
    code=None
    try:
        with (OUT/'execution.log').open('a') as lf:
            print(label,flush=True)
            print(time.time(),label,file=lf,flush=True)
            proc=subprocess.Popen([sys.executable,*args],cwd=ROOT,env=env,
                                  stdout=lf,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock_fd,))
            while proc.poll() is None:
                values=totals()
                remaining=min(4500-sum(values.values()),*[CAP[k]-values[k] for k in CAP])
                if remaining<1.5:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
                    status='cap_reached'
                    break
                try: proc.wait(timeout=min(.4,max(.01,remaining-1.4)))
                except subprocess.TimeoutExpired: pass
            code=proc.returncode
            if code==0: status='completed'
    finally:
        if proc and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
        switch(None,'stop')
        after=totals()
        write(receipt,dict(status=status,returncode=code,label=label,
               control_seconds=after['controls']-before['controls'],
               diagnostic_seconds=after['diagnostics']-before['diagnostics'],
               combined_seconds=sum(after.values())-sum(before.values()),cumulative=after))
    if status!='completed':
        raise RuntimeError(f'{label} {status}, exit code {code}; see execution.log')


def run(phase, lock_fd):
    if PATH.exists() and load()['events'] and 'end' not in load()['events'][-1]:
        raise RuntimeError('Unclosed prior attempt. Conservatively hold until its duration is reconciled.')
    switch(phase,'launch setup, checks and freeze verification')
    try:
        freeze(phase)
        # One-time CPU diagnostic construction is charged, including feature acquisition.
        ledger=load()
        if not any(r['purpose']=='offline allocation construction' for r in ledger['events']):
            t=time.time()
            duration=json.loads((OUT/'allocation.json').read_text())['construction_seconds']
            ledger['events'].insert(0,dict(phase='diagnostics',purpose='offline allocation construction',
                                           start=t-duration,end=t,offline=True))
            write(PATH,ledger)
    finally: switch(None,'setup complete')
    if phase=='controls':
        for seed,arm in ORDER:
            d=arm_directory(seed,arm)
            receipt=OUT/f'control_{seed}_{arm}_receipt.json'
            if receipt.exists() and json.loads(receipt.read_text())['status']=='completed':
                continue
            if d.exists() or receipt.exists():
                raise RuntimeError(f'Incomplete prior fit {d}; preserve its scientific and timing records')
            launch(phase,[str(OUT/'control_worker.py'),arm,str(seed)],receipt,f'{seed} {arm}',lock_fd)
            if d.is_dir():
                immutable(d/'control_receipt.json',json.loads(receipt.read_text()))
    else:
        if not all((arm_directory(s,a)/'result.json').is_file() for s,a in ORDER):
            raise RuntimeError('All paired controls must complete first')
        receipt=OUT/'diagnostic_receipt.json'
        if receipt.exists(): raise RuntimeError('Preserve previous diagnostic attempt')
        launch(phase,[str(OUT/'branch_worker.py')],receipt,'paired continuations',lock_fd)
    print('Finished',phase,totals(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=list(CAP))
    args=p.parse_args()
    with (OUT/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.phase, lock.fileno())
