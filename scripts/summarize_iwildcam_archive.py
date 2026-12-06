#!/usr/bin/env python3
"""Explain archive extras and summarize official class imbalance and ID date separation."""
import argparse,collections,csv,json,shutil,statistics
from pathlib import Path

def run(root,out):
 with (root/'metadata.csv').open() as f:rows=list(csv.DictReader(f))
 with (root/'categories.csv').open() as f:cats=list(csv.DictReader(f))
 a=json.load(open(out/'audit.json'));original=json.load(open(root/'iwildcam2021_train_annotations_final.json'));extra={Path(p).name for p in a['unreferenced_images']};original_names={i['file_name'] for i in original['images']};extra_ids={i['id'] for i in original['images'] if i['file_name'] in extra}
 label_map={r['y']:r['category_id'] for r in cats if r['y']!='99999'};summary={}
 for split in sorted({r['split'] for r in rows}):
  c=collections.Counter(r['y'] for r in rows if r['split']==split);counts=list(c.values());summary[split]={'images':sum(counts),'observed_classes':len(c),'absent_classes':sorted(set(label_map)-set(c),key=int),'empty_images':c['0'],'empty_fraction':c['0']/sum(counts),'min_present_class_count':min(counts),'classes_le_10_images':sum(v<=10 for v in counts),'classes_le_100_images':sum(v<=100 for v in counts),'max_class_count':max(counts)}
 for split,v in summary.items():
  rs=[x for x in rows if x['split']==split];c=collections.Counter(x['y'] for x in rs);v['median_present_class_count']=statistics.median(c.values());v['median_over_all_182_classes']=statistics.median(c[str(i)] for i in range(182));v['locations']=len({x['location_remapped'] for x in rs});v['sequences']=len({x['sequence_remapped'] for x in rs})
 checks={}
 for column,key in [('date',lambda r:r['datetime'][:10]),('location_and_date',lambda r:(r['location_remapped'],r['datetime'][:10])),('exact_timestamp',lambda r:r['datetime'])]:
  d=collections.defaultdict(set)
  for r in rows:
   if r['split'] in {'train','id_val','id_test'}:d[key(r)].add(r['split'])
  checks[column]={'cross_split_group_count':sum(len(s)>1 for s in d.values()),'shared_pairs':dict(collections.Counter('|'.join(sorted(s)) for s in d.values() if len(s)>1))}
 files=[p for p in root.rglob('*') if p.is_file()];archive=root.parent/'iwildcam_v2.0.tar.gz'
 report={'metadata_rows':len(rows),'archive_images':a['images'],'metadata_unreferenced_images':len(extra),'unreferenced_present_in_original_json':len(extra&original_names),'unreferenced_absent_from_original_json':len(extra-original_names),'original_json_images':len(original_names),'original_json_category_count':len(original['categories']),'unreferenced_original_category_counts':dict(collections.Counter(str(an['category_id']) for an in original['annotations'] if an['image_id'] in extra_ids)),'categories_csv_rows':len(cats),'categories_csv_note':'206 category rows include 24 excluded categories mapped to sentinel y=99999; task metadata labels remain exactly 0..181.','mapping_mismatches':sum(label_map.get(r['y'])!=r['category_id'] for r in rows),'per_split_class_summary':summary,'id_date_checks':checks,'disk':{'archive_bytes':archive.stat().st_size if archive.exists() else None,'extracted_logical_bytes':sum(p.stat().st_size for p in files),'extracted_allocated_bytes':sum(p.stat().st_blocks*512 for p in files),'free_bytes_after':shutil.disk_usage(root).free},'extras_interpretation':'Exact publisher checksum confirms these extra JPEGs belong to the official archive. 285 have original JSON annotations in categories excluded from the remapped task; 14,326 lack entries in that JSON. Release notes describe removals (e.g. human/indoor images); individual exclusion reasons are not recorded here. Official metadata alone defines task membership; extras remain untouched and are not loaded.'}
 (out/'archive_and_class_summary.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('data/iwildcam-wilds-v2'));p.add_argument('--out',type=Path,default=Path('results/iwildcam_preparation'));a=p.parse_args();run(a.root,a.out)
