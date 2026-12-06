"""Use one 900-second wall-clock window across interruptions and retries."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    tmp = path.with_suffix('.building')
    with tmp.open('w') as stream:
        json.dump(data, stream, allow_nan=False, separators=(',', ':'))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def load(path):
    return json.loads(path.read_text())


def now_elapsed(budget):
    return max(time.monotonic() - budget['start_monotonic'], time.time() - budget['start_unix'])


def event(name, **details):
    clock = load(HERE / 'budget.json')
    with (HERE / 'ledger.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(event=name, unix=time.time(), elapsed_seconds=now_elapsed(clock), **details))+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def supervise():
    from gate_checks import verify_freeze
    lock = (HERE / 'execution.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_freeze()
    clockfile = HERE / 'budget.json'
    if not clockfile.exists():
        save(clockfile, dict(start_utc=stamp(), start_unix=time.time(), start_monotonic=time.monotonic(), cap_seconds=900))
    clock = load(clockfile)
    remaining = 897 - now_elapsed(clock)
    if remaining < 10:
        raise TimeoutError('Budget exhausted')
    event('supervisor_start', remaining_seconds=remaining, runner_sha256=digest(HERE/'run_backend.py'))
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0', PYTHONDONTWRITEBYTECODE='1', CPE_SUPERVISOR=str(os.getpid()))
    with (HERE/'execution.log').open('a', buffering=1) as log:
        child = subprocess.Popen([sys.executable,'-B','-u',str(HERE/'run_backend.py')],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            status = child.wait(timeout=max(0,897-now_elapsed(clock)))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            status = 124
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    event('supervisor_exit',status=status)
    save(HERE/'receipt.json',dict(end_utc=stamp(),elapsed_seconds=now_elapsed(clock),cap_seconds=900,status=status))
    return status


if __name__ == '__main__':
    sys.exit(supervise())
