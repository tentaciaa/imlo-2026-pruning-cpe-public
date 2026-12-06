#!/usr/bin/env python3
"""Offline, fail-closed iWildCam extraction and exhaustive image/metadata audit.

No downloads, model training, or data selection. Extraction never overwrites a target.
"""
import argparse, collections, csv, hashlib, json, os, shutil, tarfile, tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

EXPECTED_SHA256 = '05c872f46eee44315f79bc90f4098c69ae3799a2b95116db02292ea1b4e370d2'
PUBLISHER_REVISION = '78b5e7d858adb01cb5661c7b5f8666a4e91be2cb'

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def extract(archive, target):
    digest = sha256(archive)
    if digest != EXPECTED_SHA256: raise ValueError(f'Archive SHA256 mismatch: {digest}')
    if target.exists(): raise FileExistsError(f'Refusing to overwrite {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        names = set()
        for m in members:
            p = Path(m.name)
            if p.is_absolute() or '..' in p.parts or not (m.isfile() or m.isdir()):
                raise ValueError(f'Unsafe archive member: {m.name}')
            normalized = str(p)
            if normalized in names: raise ValueError(f'Duplicate archive member: {m.name}')
            names.add(normalized)
        total = sum(m.size for m in members)
        if shutil.disk_usage(target.parent).free < total + 1024**3:
            raise OSError('Insufficient free space including 1 GiB reserve')
        stage = Path(tempfile.mkdtemp(prefix='.iwildcam-extract-', dir=target.parent))
        try:
            tar.extractall(stage, members=members, filter='data')
            stage.rename(target)
        except BaseException:
            shutil.rmtree(stage)
            raise
    return {'path': str(archive.resolve()), 'bytes': archive.stat().st_size,
            'sha256': digest, 'expected_sha256': EXPECTED_SHA256,
            'checksum_match': True, 'members': len(members), 'uncompressed_bytes': total,
            'publisher': 'https://huggingface.co/datasets/pangwei/wilds-iwildcam/tree/' + PUBLISHER_REVISION,
            'publisher_revision': PUBLISHER_REVISION,
            'reference_note': 'Pinned publisher SHA256; independently retrieved publisher_tree.json and publisher_SHA256SUMS are stored alongside this report when available.'}

def inspect_image(path):
    try:
        digest = sha256(path)
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            size, mode = im.size, im.mode
        return str(path), digest, size, mode, None
    except Exception as e: return str(path), None, None, None, f'{type(e).__name__}: {e}'

def audit(root, report_dir, workers):
    report_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in root.rglob('*') if p.is_file())
    images = [p for p in files if p.suffix.lower() in {'.jpg','.jpeg','.png'}]
    metadata_files = [p for p in files if p.name == 'metadata.csv']
    if len(metadata_files) != 1: raise ValueError(f'Expected exactly one metadata.csv; found {metadata_files}')
    with metadata_files[0].open(newline='') as f:
        reader = csv.DictReader(f); columns = reader.fieldnames; rows = list(reader)
    def field(candidates): return next((c for c in candidates if c in columns), None)
    filename = field(['filename','file_name','image_id','image'])
    label = field(['y','category_id','label']); split = field(['split']); location = field(['location_remapped','location','location_id'])
    sequence = field(['sequence_remapped','sequence','seq_id','sequence_id']); timestamp = field(['datetime','timestamp','date_captured'])
    if not filename or not label or not split: raise ValueError(f'Missing required filename/label/split columns: {columns}')
    image_by_name = collections.defaultdict(list)
    for p in images: image_by_name[p.name].append(p)
    row_paths, missing, ambiguous = {}, [], []
    for i,r in enumerate(rows):
        raw = r[filename]; candidates = image_by_name.get(Path(raw).name, [])
        exact = [p for p in candidates if str(p.relative_to(root)).endswith(raw)]
        choices = exact or candidates
        if len(choices) == 1: row_paths[i] = str(choices[0])
        elif not choices: missing.append({'row':i,'filename':raw})
        else: ambiguous.append({'row':i,'filename':raw})
    by_path = collections.defaultdict(list)
    for i,p in row_paths.items(): by_path[p].append(i)
    hashes, failures, sizes, modes = collections.defaultdict(list), [], collections.Counter(), collections.Counter()
    with (report_dir/'image_inventory.csv').open('w', newline='') as f, ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.writer(f); writer.writerow(['path','sha256','width','height','mode','error'])
        for p,digest,size,mode,error in pool.map(inspect_image, images):
            writer.writerow([str(Path(p).relative_to(root)),digest,*(size or ('','')),mode,error])
            if error: failures.append({'path':p,'error':error})
            else: hashes[digest].append(p); sizes[f'{size[0]}x{size[1]}'] += 1; modes[mode] += 1
    duplicates = []; leakage = []
    for digest,paths in hashes.items():
        if len(paths)<2: continue
        indices = [i for p in paths for i in by_path[p]]
        splits = sorted({rows[i][split] for i in indices})
        item = {'sha256':digest,'paths':[str(Path(p).relative_to(root)) for p in paths],'splits':splits}
        duplicates.append(item)
        if len(splits)>1: leakage.append(item)
    split_counts = collections.Counter(r[split] for r in rows)
    class_by_split = {s:dict(collections.Counter(r[label] for r in rows if r[split]==s)) for s in split_counts}
    def group_overlap(column):
        if not column:return None
        groups=collections.defaultdict(set)
        for r in rows:
            if r[column].strip():groups[r[column]].add(r[split])
        return {'unique':len(groups),'cross_split_groups':{k:sorted(v) for k,v in groups.items() if len(v)>1},'missing':sum(not r[column].strip() for r in rows)}
    times = {'column':timestamp,'missing':0,'invalid':[],'ranges_by_split':{},'timezone_note':'Camera timestamps are reported as stored. Naive timestamps have unknown timezone; no UTC conversion is inferred.'}
    if timestamp:
        by_split=collections.defaultdict(list); awareness=collections.Counter()
        for i,r in enumerate(rows):
            raw=r[timestamp].strip()
            if not raw:times['missing']+=1;continue
            try:
                parsed=datetime.fromisoformat(raw.replace('Z','+00:00')); awareness['aware' if parsed.tzinfo else 'naive']+=1
                by_split[r[split]].append(raw)
            except ValueError:times['invalid'].append({'row':i,'value':raw})
        times['timezone_awareness']=dict(awareness)
        times['ranges_by_split']={s:{'lexical_min':min(v),'lexical_max':max(v),'count':len(v)} for s,v in by_split.items()}
    referenced=set(row_paths.values())
    report={'audited_at_utc':datetime.now(timezone.utc).isoformat(),'root':str(root.resolve()),'metadata_path':str(metadata_files[0]),'columns':columns,'metadata_rows':len(rows),'files':len(files),'images':len(images),'all_images_decoded':not failures,'image_failures':failures,'missing_images':missing,'ambiguous_images':ambiguous,'unreferenced_images':[str(p.relative_to(root)) for p in images if str(p) not in referenced],'repeated_metadata_filenames':{k:v for k,v in collections.Counter(r[filename] for r in rows).items() if v>1},'split_counts':dict(split_counts),'classes':len({r[label] for r in rows}),'class_counts_by_split':class_by_split,'locations':group_overlap(location),'sequences':group_overlap(sequence),'timestamps':times,'dimensions':dict(sizes),'modes':dict(modes),'duplicate_content_groups':duplicates,'cross_split_content_leakage':leakage,'split_semantics_note':'Raw official split values retained; no training or test-based selection performed.'}
    report['unreferenced_image_policy']='Official metadata defines membership. Extra publisher-archive images are retained, reported, and excluded from loaders; their presence alone does not invalidate referenced task data.'
    report['hash_scope']='SHA256 of original encoded image bytes; pixel equality and train adjacent-frame similarity are evaluated separately by audit_iwildcam_pixels.py.'
    report['structural_pass']=not(failures or missing or ambiguous or report['repeated_metadata_filenames'])
    (report_dir/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path);p.add_argument('--root',type=Path,default=Path('data/iwildcam-wilds-v2'))
    p.add_argument('--report-dir',type=Path,default=Path('results/iwildcam_preparation'));p.add_argument('--workers',type=int,default=8)
    args=p.parse_args();args.report_dir.mkdir(parents=True,exist_ok=True)
    if args.archive:
        provenance=extract(args.archive,args.root)
        (args.report_dir/'archive_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    report=audit(args.root,args.report_dir,args.workers)
    print(json.dumps({k:report[k] for k in ['metadata_rows','images','all_images_decoded','structural_pass','split_counts']},indent=2))
    return 0 if report['structural_pass'] else 1
if __name__=='__main__': raise SystemExit(main())
