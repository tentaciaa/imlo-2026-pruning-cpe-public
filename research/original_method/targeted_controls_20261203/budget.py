"""Sequential, durable active-wall accounting for the two authorized MPS phases."""
import json
import os
from pathlib import Path
import time
from contextlib import contextmanager

OUT = Path(__file__).resolve().parent
PATH = OUT / 'budget.json'
CAP = {'controls':2700., 'diagnostics':1800.}
UPDATE_CAP = 320


def write(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def load():
    if not PATH.exists():
        return {'caps_seconds':CAP, 'combined_cap_seconds':4500, 'branch_update_cap':UPDATE_CAP, 'events':[]}
    return json.loads(PATH.read_text())


def totals(ledger=None, now=None):
    ledger = load() if ledger is None else ledger
    now = time.time() if now is None else now
    values = dict.fromkeys(CAP, 0.)
    for event in ledger['events']:
        values[event['phase']] += max(0, event.get('end', now) - event['start'])
    return values


def switch(phase, purpose):
    if phase is not None and phase not in CAP:
        raise ValueError(phase)
    ledger = load()
    now = time.time()
    if ledger['events'] and 'end' not in ledger['events'][-1]:
        ledger['events'][-1]['end'] = now
    if phase is not None:
        ledger['events'].append(dict(phase=phase, purpose=purpose, start=now))
    ledger['seconds_at_last_transition'] = totals(ledger, now)
    write(PATH, ledger)


@contextmanager
def diagnostic_preparation(label):
    switch('diagnostics', label)
    try:
        yield
    finally:
        switch('controls', 'control work after checkpoint preparation')


def reserve_update(metadata=None, **kwargs):
    """Charge before each individual branch optimizer step; failed attempts stay charged."""
    if os.environ.get('TARGETED_PARENT') != str(os.getppid()):
        raise RuntimeError('Diagnostic optimizer steps require the campaign supervisor')
    ledger = load()
    event = ledger['events'][-1]
    if event['phase'] != 'diagnostics' or 'end' in event:
        raise RuntimeError('No diagnostic budget is active')
    if time.time() >= float(os.environ['TARGETED_DEADLINE']) - 1:
        raise TimeoutError('Diagnostic deadline')
    path = OUT/'branch_updates.jsonl'
    with path.open('a+') as stream:
        stream.seek(0)
        count = sum(1 for line in stream if line.strip())
        if count >= UPDATE_CAP:
            raise RuntimeError('Diagnostic branch update allocation exhausted')
        stream.write(json.dumps(dict(reservation=count+1, unix=time.time(), metadata=metadata, **kwargs))+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    return count+1
