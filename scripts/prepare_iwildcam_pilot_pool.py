#!/usr/bin/env python3
"""Reproduce fixed, proportional train-only pilot membership without image access."""
import collections, csv, hashlib, json, random, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data.iwildcam import IWildCamDataset
from src.data.splits import stratified_indices

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 root=Path('data/iwildcam-wilds-v2'); out=Path('results/iwildcam_pilot/pool');out.mkdir(parents=True,exist_ok=True)
 ds=IWildCamDataset(root,'train'); records=ds.records(); indices=list(stratified_indices(ds.targets,10000,101));random.Random(101).shuffle(indices)
 names={ds.metadata_at(i)['filename'] for i in indices}; ids=[records[i].sample_id for i in indices]
 assert len(set(ids))==10000
 rows=[dict(pool_index=j,sample_id=records[i].sample_id,source_index=i,**ds.metadata_at(i)) for j,i in enumerate(indices)]
 with (out/'pool.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 dump(out/'pool.json',{'dataset':'iwildcam','version':'2.0','official_split':'train','pool_seed':101,'order_seed':101,'selection':'existing stratified_indices proportional largest remainder; no minimum class quotas','sample_ids':ids,'original_indices':indices,'metadata_global_indices':[ds.original_indices[i] for i in indices]})
 full=collections.Counter(ds.targets); sub=collections.Counter(r['target'] for r in rows)
 cameras=collections.Counter(r['camera_id'] for r in rows); seq=collections.Counter(r['sequence_id'] for r in rows)
 for filename,key,allcounts,counts in [('class_coverage.csv','class_id',full,sub),('camera_coverage.csv','camera_id',collections.Counter(ds.metadata_at(i)['camera_id'] for i in range(len(ds))),cameras),('sequence_coverage.csv','sequence_id',collections.Counter(ds.metadata_at(i)['sequence_id'] for i in range(len(ds))),seq)]:
  with (out/filename).open('w',newline='') as f:
   w=csv.writer(f);w.writerow([key,'official_train_count','pool_count','fraction_retained']);w.writerows((k,n,counts[k],counts[k]/n) for k,n in sorted(allcounts.items()))
 # Read historical audit artifacts only. No new validation/test pixels or labels accessed.
 priorpath=Path('results/iwildcam_preparation/pixel_analysis.json'); prior=json.loads(priorpath.read_text())
 pairs=[p for p in prior['train_adjacent_sequence_proxy']['pairs'] if p['a'] in names and p['b'] in names]
 name2id={r['filename']:r['sample_id'] for r in rows}
 for p in pairs:p.update(a_id=name2id[p['a']],b_id=name2id[p['b']])
 dump(out/'train_near_duplicate_links.json',{'definition':'Historically precomputed adjacent official-train frames <=5 seconds and grayscale dHash64 Hamming <=4; endpoints both in pool; descriptive proxy, not semantic duplication','source_sha256':digest(priorpath),'pairs':pairs})
 historical=[]; duplicate_idval_names=set()
 for g in prior['cross_split_exact_rgb_duplicates']:
  hits=sorted(names.intersection(g['filenames']))
  if hits and 'id_val' in g['splits']: duplicate_idval_names.update(set(g['filenames'])-names)
  if hits: historical.append({'pool_sample_ids':[name2id[n] for n in hits],'historical_splits':g['splits'],'historical_group_size':len(g['filenames'])})
 # Verify membership using split field and filename only for every metadata row.
 idval_duplicates=[]
 overlaps=collections.Counter(); sequence_overlap=collections.Counter();poolseq=set(seq)
 with (root/'metadata.csv').open() as f:
  for global_index,r in enumerate(csv.DictReader(f)):
   if r['split']=='id_val' and r['filename'] in duplicate_idval_names:idval_duplicates.append({'sample_id':f'iwildcam:2.0:id_val:{global_index}','filename':r['filename'],'original_index':global_index})
   if r['split']!='train':
    if r['filename'] in names:overlaps[r['split']]+=1
    if int(r['sequence_remapped']) in poolseq:sequence_overlap[r['split']]+=1
 assert not overlaps and not sequence_overlap
 dump(out/'id_val_duplicate_sensitivity.json',{'definition':'Historical exact RGB groups touching selected train IDs; id_val only. Exclude these IDs from an additional ID diagnostic, never training or OOD validation. No labels/pixels accessed.','ids_to_exclude':[r['sample_id'] for r in idval_duplicates],'records':idval_duplicates})
 exact=[g for g in prior['exact_rgb_duplicate_groups'] if set(g['splits'])=={'train'} and len(names.intersection(g['filenames']))>=2]
 report={'pool_n':len(rows),'official_train_n':len(ds),'pool_sha256':digest(out/'pool.json'),'ordered_sample_ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'metadata_sha256':digest(root/'metadata.csv'),'class_count':len(sub),'official_train_class_count':len(full),'missing_classes':sorted(set(full)-set(sub)),'rare_train_classes_le10':sum(n<=10 for n in full.values()),'rare_train_classes_le10_observed':sum(full[k]<=10 for k in sub),'camera_count':len(cameras),'sequence_count':len(seq),'sequences_with_two_or_more_pool_frames':sum(n>=2 for n in seq.values()),'frames_in_sequences_with_two_or_more_pool_frames':sum(n for n in seq.values() if n>=2),'pool_near_duplicate_links':len(pairs),'train_exact_rgb_groups_with_two_or_more_pool_frames':len(exact),'split_filename_overlap':dict(overlaps),'split_sequence_overlap':dict(sequence_overlap),'all_ids_official_train':all(':train:' in sid for sid in ids),'new_image_pixels_read':False,'nontrain_labels_parsed':False,'historical_cross_split_exact_duplicates_touching_pool':historical,'cross_split_duplicate_policy':'Official membership unchanged. Historical train-test/train-id_val duplicate groups are reported, never used to select/remove training. Thus ID/sequence separation does not guarantee pixel-disjoint validation/test. Test not evaluated.'}
 dump(out/'coverage.json',report)
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
