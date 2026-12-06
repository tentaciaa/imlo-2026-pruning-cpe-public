#!/usr/bin/env python3
"""Full decoded RGB equality plus train-only adjacent-frame perceptual proxy."""
import argparse,collections,csv,hashlib,json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from PIL import Image

def image_hash(p):
 with Image.open(p) as im:
  rgb=im.convert('RGB');h=hashlib.sha256();h.update(str(rgb.size).encode());h.update(rgb.tobytes())
  small=rgb.convert('L').resize((9,8),Image.Resampling.LANCZOS);v=list(small.getdata());bits=0
  for y in range(8):
   for x in range(8):bits=(bits<<1)|(v[y*9+x]>v[y*9+x+1])
  return p.name,h.hexdigest(),bits

def run(root,out,workers):
 with (root/'metadata.csv').open() as f:rows=list(csv.DictReader(f))
 images=sorted((root/'train').glob('*.jpg'));by_name={r['filename']:r for r in rows};groups=collections.defaultdict(list);dhash={}
 with (out/'pixel_inventory.csv').open('w',newline='') as f,ThreadPoolExecutor(max_workers=workers) as pool:
  w=csv.writer(f);w.writerow(['filename','rgb_sha256','dhash64'])
  for name,h,d in pool.map(image_hash,images):w.writerow([name,h,f'{d:016x}']);groups[h].append(name);dhash[name]=d
 duplicates=[];cross=[]
 for h,names in groups.items():
  if len(names)<2:continue
  splits=sorted({by_name[n]['split'] for n in names if n in by_name});g={'rgb_sha256':h,'filenames':names,'splits':splits};duplicates.append(g)
  if len(splits)>1:cross.append(g)
 seq=collections.defaultdict(list)
 for r in rows:
  if r['split']=='train':seq[r['sequence_remapped']].append(r)
 hist=collections.Counter();short=near=zero=0;pairs=0;near_pairs=[]
 for sid,rs in seq.items():
  rs.sort(key=lambda r:(r['datetime'],r['filename']))
  for a,b in zip(rs,rs[1:]):
   gap=(datetime.fromisoformat(b['datetime'])-datetime.fromisoformat(a['datetime'])).total_seconds();distance=(dhash[a['filename']]^dhash[b['filename']]).bit_count();pairs+=1
   bucket='0' if gap==0 else '<=1s' if gap<=1 else '<=5s' if gap<=5 else '<=60s' if gap<=60 else '>60s';hist[bucket]+=1
   if gap<=5:short+=1
   if distance==0:zero+=1
   if gap<=5 and distance<=4:
    near+=1;near_pairs.append({'sequence':sid,'a':a['filename'],'b':b['filename'],'seconds':gap,'dhash_hamming':distance,'same_label':a['y']==b['y']})
 report={'rgb_hash_definition':'SHA256 of RGB decoded dimensions and pixel bytes; includes all archived JPEGs, with split attribution only from official metadata.','images':len(images),'exact_rgb_duplicate_groups':duplicates,'cross_split_exact_rgb_duplicates':cross,'train_adjacent_sequence_proxy':{'sequences':len(seq),'adjacent_pairs':pairs,'interval_histogram':dict(hist),'pairs_within_5_seconds':short,'dhash_equal_pairs':zero,'within_5_seconds_and_dhash_hamming_le_4':near,'pairs':near_pairs,'limitation':'64-bit grayscale dHash is a lightweight adjacent-frame similarity proxy, not validated semantic duplication. Threshold <=4 and <=5 seconds are descriptive, not used to select or remove data. No all-pairs near-duplicate search performed.'}}
 (out/'pixel_analysis.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:len(report[k]) for k in ['exact_rgb_duplicate_groups','cross_split_exact_rgb_duplicates']}))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('data/iwildcam-wilds-v2'));p.add_argument('--out',type=Path,default=Path('results/iwildcam_preparation'));p.add_argument('--workers',type=int,default=8);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);run(a.root,a.out,a.workers)
