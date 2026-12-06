"""Freeze four train-only diagnostic matchings and an outcome-blind OOD validation slice."""
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PILOT = ROOT / 'results/iwildcam_pilot'
DATA = ROOT / 'data/iwildcam-wilds-v2'
SEEDS = (511, 512)
STEPS = (59, 118, 177)


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def gray_hash(filename):
    with Image.open(DATA/'train'/filename) as im:
        a = np.asarray(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(a[:, :-1] > a[:, 1:]).tobytes(), 'big')


def build():
    start = time.perf_counter()
    with (PILOT/'pool/pool.csv').open() as f:
        rows = list(csv.DictReader(f))
    byid = {r['sample_id']: r for r in rows}
    ids = list(byid)
    assert ids == json.loads((PILOT/'pool/pool.json').read_text())['sample_ids']
    common = set.intersection(*[{ids[i] for i in np.random.RandomState(seed+100).choice(len(ids), 7500, False)} for seed in SEEDS])
    losses = {}
    with (PILOT/'full/processed_batches.jsonl').open() as f:
        for line in f:
            entry = json.loads(line)
            losses.update(zip(entry['sample_ids'], entry['losses']))
    links = json.loads((PILOT/'pool/train_near_duplicate_links.json').read_text())['pairs']
    matches = []
    features = {}
    feature_seconds = 0
    def code(sid):
        nonlocal feature_seconds
        if sid not in features:
            t = time.perf_counter()
            features[sid] = gray_hash(byid[sid]['filename'])
            feature_seconds += time.perf_counter() - t
        return features[sid]
    for p in sorted(links, key=lambda p:key('target-v1:'+p['a_id'])):
        a,b = p['a_id'],p['b_id']
        if not(p['same_label'] and 1<=p['dhash_hamming']<=4 and 0<=p['seconds']<=5 and a in common and b in common):
            continue
        y = int(byid[a]['target'])
        if y == 0 or any(y==m['label'] for m in matches):
            continue
        seq = lambda sid: byid[sid]['sequence_id']
        cam = lambda sid: byid[sid]['camera_id']
        if any(seq(a) in m['sequences'].values() for m in matches):
            continue
        candidates = [i for i in common if byid[i]['target']==str(y) and cam(i)!=cam(a) and seq(i)!=seq(a)]
        def take(ref, forbidden=()):
            for i in sorted(candidates, key=lambda i:(abs(losses[i]-losses[ref]),key('match-v1:'+i))):
                if any(seq(i)==seq(j) or cam(i)==cam(j) for j in forbidden):
                    continue
                if (code(a)^code(i)).bit_count()>=24:
                    return i
        c=take(b)
        if c is None:
            continue
        d=take(a, [c])
        if d is None:
            continue
        roles=dict(target=a, similar=b, dissimilar=c, replacement=d)
        hd={k:(code(a)^code(i)).bit_count() for k,i in roles.items()}
        assert hd['similar']==p['dhash_hamming']
        matches.append(dict(name=['core','early','middle','final'][len(matches)],label=y,ids=roles,
                            historical_full_final_loss={k:losses[i] for k,i in roles.items()},
                            target_hamming=hd,sequences={k:seq(i) for k,i in roles.items()},
                            cameras={k:cam(i) for k,i in roles.items()},gap_seconds=p['seconds']))
        if len(matches)==4:
            break
    assert len(matches)==4
    val=[]
    with (DATA/'metadata.csv').open() as f:
        for i,r in enumerate(csv.DictReader(f)):
            if r['split']=='val':
                sid=f'iwildcam:2.0:val:{i}'
                val.append(dict(id=sid, label=int(r['y']), filename=r['filename']))
    val=sorted(val,key=lambda r:key('fixed-ood-256-v1:'+r['id']))[:256]
    cells=[]
    avoid={s for m in matches for s in m['ids'].values()}
    for seed in SEEDS:
        for step in STEPS:
            for m in matches:
                if m['name'] not in ['core',{59:'early',118:'middle',177:'final'}[step]] and not (seed==511 and step==177 and m['name']=='early'):
                    continue
                salt=f"branch-bg-v1:{seed}:{m['name']}"
                candidates=[i for i in ids if i not in avoid]
                bg=random.Random(salt).sample(candidates,510)
                order=[(c,a) for c in ('similar','dissimilar') for a in ('process','omit','replace')]
                random.Random(f'branch-order-v1:{seed}:{step}:{m["name"]}').shuffle(order)
                cells.append(dict(seed=seed, step=step,matching=m['name'],background=bg,
                                  aug_salt=salt,order=order))
    assert len(cells)==13
    out=dict(matches=matches, cells=cells,val=val,val_support=Counter(v['label'] for v in val),
             eligible_pool_intersection=len(common),features_computed=len(features),
             feature_seconds=feature_seconds,construction_seconds=time.perf_counter()-start)
    path=HERE/'allocation.json'
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(out,indent=1))
    plate=Image.new('RGB',(4*180,4*146),'white')
    draw=ImageDraw.Draw(plate)
    for j,m in enumerate(matches):
        for k,(role,sid) in enumerate(m['ids'].items()):
            with Image.open(DATA/'train'/byid[sid]['filename']) as im:
                im.thumbnail((180,120))
                plate.paste(im,(k*180,j*146+21))
            draw.text((k*180,j*146+2),f'{m["name"]} {role} y={m["label"]}', fill='black')
    plate.save(HERE/'train_matching_plate.jpg')
    print([(m['name'],m['label'],m['target_hamming']) for m in matches])
    print('slice classes:',len(out['val_support']),'construction seconds:',out['construction_seconds'])

if __name__=='__main__':
    build()
