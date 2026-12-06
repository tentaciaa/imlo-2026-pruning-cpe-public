"""Single durable budget for this diagnostic. Run only after the offline gate."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'budget.json'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def write(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, allow_nan=False, separators=(',', ':'))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)

def elapsed():
    clock = read(CLOCK)
    return max(time.monotonic()-clock['monotonic'], time.time()-clock['unix'])

def event(name, **data):
    with (HERE/'ledger.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(event=name, elapsed=elapsed(), **data))+'\n')
        stream.flush()
        os.fsync(stream.fileno())

def guard():
    if os.environ.get('PAIR_SUPERVISOR') != str(os.getppid()) or elapsed() >= 1770:
        raise RuntimeError('Supervisor absent or recording reserve reached')

def reserve(seconds, key):
    guard()
    if 1800-elapsed()<seconds+30:
        event('budget_stop', key=key, required_seconds=seconds+30)
        raise TimeoutError('insufficient remaining budget')

def main():
    if sys.flags.optimize:
        raise RuntimeError('Optimized Python disables integrity assertions')
    lock = (HERE/'execution.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    freezes = [(HERE.parent,'freeze.sha256'),(HERE,'sources.sha256')]
    for folder,name in freezes:
        for line in (folder/name).read_text().splitlines():
            digest, path = line.split('  ', 1)
            assert sha(folder/path) == digest, path
    if not CLOCK.exists():
        write(CLOCK, dict(monotonic=time.monotonic(), unix=time.time(), cap_seconds=1800))
    if elapsed() >= 1680 or (HERE/'receipt.json').exists() or (HERE/'ledger.jsonl').exists():
        raise SystemExit('closed window or previous attempt; preserved, no automatic reruns')
    event('launch', scripts={p.name:sha(p) for p in HERE.glob('*.py')}, protocol=sha(HERE.parent/'freeze.sha256'), source_manifest=sha(HERE/'sources.sha256'))
    env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0', PYTHONDONTWRITEBYTECODE='1', PAIR_SUPERVISOR=str(os.getpid()))
    with (HERE/'worker.log').open('a') as log:
        worker=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'paired_worker.py')],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            status=worker.wait(timeout=max(0,1790-elapsed()))
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
            status=124
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    event('exit',status=status)
    write(HERE/'receipt.json',dict(status=status,elapsed_seconds=elapsed(),cap_seconds=1800))
    return status

if __name__=='__main__':
    sys.exit(main())
