#!/usr/bin/env python3
"""Analyze official metadata without selecting training examples or tuning on test."""
import argparse,collections,csv,json
from datetime import datetime,timezone
from pathlib import Path

def summarize(root):
 with (root/'metadata.csv').open() as f:rows=list(csv.DictReader(f))
 splits=sorted({r['split'] for r in rows});out={'audited_at_utc':datetime.now(timezone.utc).isoformat(),'split_counts':dict(collections.Counter(r['split'] for r in rows)), 'missing_by_column':{k:sum(not r[k].strip() for r in rows) for k in rows[0] if k}, 'split_checks':{},'metadata_groups':{},'class_analysis':{}}
 expected={'train':129809,'val':14961,'id_val':7314,'test':42791,'id_test':8154}
 out['split_checks']['official_expected_counts']=expected;out['split_checks']['counts_match']=out['split_counts']==expected
 for col in ['location_remapped','location','sequence_remapped','seq_id']:
  groups=collections.defaultdict(set)
  for r in rows:groups[r[col]].add(r['split'])
  cross={k:sorted(v) for k,v in groups.items() if len(v)>1}
  pairs=collections.Counter()
  for v in groups.values():
   for i,a in enumerate(sorted(v)):
    for b in sorted(v)[i+1:]:pairs[f'{a}|{b}']+=1
  out['metadata_groups'][col]={'unique':len(groups),'cross_split_group_count':len(cross),'cross_split_pairs':dict(pairs),'cross_split_groups':cross}
 labels=sorted({int(r['y']) for r in rows});class_sets={s:{int(r['y']) for r in rows if r['split']==s} for s in splits}
 out['class_analysis']={'observed_labels':labels,'observed_class_count':len(labels),'output_dimension_from_max_label':max(labels)+1,'missing_within_label_range':sorted(set(range(max(labels)+1))-set(labels)),'class_counts_by_split':{s:dict(collections.Counter(r['y'] for r in rows if r['split']==s)) for s in splits},'classes_absent_from_train_by_split':{s:sorted(v-class_sets['train']) for s,v in class_sets.items()},'category_to_label_inconsistent':{}}
 mapping=collections.defaultdict(set)
 for r in rows:mapping[r['category_id']].add(r['y'])
 out['class_analysis']['category_to_label_inconsistent']={k:sorted(v) for k,v in mapping.items() if len(v)>1}
 seq=collections.defaultdict(list)
 for r in rows:seq[r['sequence_remapped']].append(r)
 multi_label={k:sorted({r['y'] for r in v}) for k,v in seq.items() if len({r['y'] for r in v})>1}
 spans=[];span_anomalies=[];invalid=[];missing=0;aware=0;naive=0;by_split=collections.defaultdict(list)
 for r in rows:
  raw=r['datetime'].strip()
  if not raw:missing+=1;continue
  try:
   d=datetime.fromisoformat(raw.replace('Z','+00:00'));by_split[r['split']].append(d)
   if d.tzinfo:aware+=1
   else:naive+=1
  except ValueError:invalid.append({'filename':r['filename'],'datetime':raw})
 for k,v in seq.items():
  try:
   ts=[datetime.fromisoformat(r['datetime']) for r in v if r['datetime'].strip()]
   if ts:
    span=(max(ts)-min(ts)).total_seconds();spans.append(span)
    if span>60:span_anomalies.append({'sequence':k,'split':v[0]['split'],'span_seconds':span,'images':len(v),'min':min(ts).isoformat(),'max':max(ts).isoformat()})
  except (ValueError,TypeError):pass
 out['timestamps']={'missing':missing,'invalid':invalid,'naive':naive,'aware':aware,'timezone_note':'Camera local times have no timezone offset; no geographic timezone or UTC conversion is inferred. Audit generation time is explicitly UTC.','ranges_by_split':{s:{'min':min(v).isoformat(),'max':max(v).isoformat()} for s,v in by_split.items()}}
 out['sequences']={'unique':len(seq),'length_distribution':dict(collections.Counter(len(v) for v in seq.values())),'multi_label_count':len(multi_label),'multi_label_sequences':multi_label,'max_timestamp_span_seconds':max(spans,default=None),'timestamp_spans_over_60_seconds':sorted(span_anomalies,key=lambda x:x['span_seconds'],reverse=True)}
 out['interpretation']=['Location overlap between train/id_val/id_test is intended by official in-distribution design.','Exact content duplicates across splits and sequence overlap are reported as integrity observations; they do not trigger dataset modification or test-based selection.','Observed labels are remapped y values; output dimension from max(y)+1 is reported explicitly. Original category_id is a separate sparse identifier.']
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('data/iwildcam-wilds-v2'));p.add_argument('--output',type=Path,default=Path('results/iwildcam_preparation/metadata_analysis.json'));a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(summarize(a.root),indent=2)+'\n');print(a.output)
