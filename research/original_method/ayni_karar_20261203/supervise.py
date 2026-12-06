"""Absolute wall-clock cap shared across setup, attempts and worker processes."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
clock = json.loads((HERE/'clock.json').read_text())


def record(event, **details):
    now = time.time()
    with (HERE/'cost.jsonl').open('a') as out:
        out.write(json.dumps(dict(unix=now, elapsed_seconds=now-clock['start_unix'], event=event, **details))+'\n')
        out.flush()
        os.fsync(out.fileno())


if __name__ == '__main__':
    lock = (HERE/'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    remaining = clock['deadline_unix'] - time.time() - 4
    if remaining < 60:
        raise TimeoutError('Insufficient budget for a complete decision')
    record('supervisor_start', preceding_setup_seconds=time.time()-clock['start_unix'])
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0', PYTHONDONTWRITEBYTECODE='1',
               PAIRED_SUPERVISOR=str(os.getpid()))
    with (HERE/'execution.log').open('a', buffering=1) as log:
        worker = subprocess.Popen([sys.executable, '-B', '-u', str(HERE/'worker.py')],
                                  env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            status = worker.wait(timeout=max(0, clock['deadline_unix']-time.time()-4))
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
            record('hard_stop')
            status = 124
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
        record('supervisor_exit', status=status)
        sys.exit(status)
