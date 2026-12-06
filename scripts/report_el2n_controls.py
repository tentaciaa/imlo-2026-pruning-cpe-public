"""Read-only pilot analysis and optional verified full400 control report."""
import csv,json,statistics,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OLD=ROOT/'results/baseline_pilot_20261127';OUT=ROOT/'results/el2n_controls_20261127'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def csvwrite(name,rows):
 with (OUT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(xs):return {'mean':statistics.mean(xs),'sample_sd':statistics.stdev(xs),'n':len(xs)}
def main():
 OUT.mkdir(exist_ok=True)
 methods=['full','random','el2n'];seeds=[1401,1402,1403];acq=read(OLD/'acquisition_cost.json')
 runs={(m,s):read(OLD/f'{m}_{s}_result.json') for m in methods for s in seeds}
 ceiling=min(r['history'][-1]['cumulative_wall_seconds']+acq[m]['wall_seconds'] for (m,s),r in runs.items())
 rows=[]
 for (m,s),r in runs.items():
  eligible=[h for h in r['history'] if h['cumulative_wall_seconds']+acq[m]['wall_seconds']<=ceiling+1e-10]
  assert eligible
  h=eligible[-1];used=h['cumulative_wall_seconds']+acq[m]['wall_seconds']
  rows.append(dict(method=m,seed=s,epoch=h['epoch']+1,steps=h['steps'],accuracy=h['validation']['accuracy'],acquisition_seconds=acq[m]['wall_seconds'],target_curve_seconds=h['cumulative_wall_seconds'],used_seconds=used,ceiling_seconds=ceiling,unused_seconds=ceiling-used))
 csvwrite('budget_ceiling.csv',rows)
 paired=[]
 for a,b in [('el2n','random'),('el2n','full'),('random','full')]:
  for s in seeds:
   x=next(r for r in rows if r['method']==a and r['seed']==s); y=next(r for r in rows if r['method']==b and r['seed']==s)
   paired.append(dict(comparison=f'{a}-{b}',seed=s,accuracy_difference_pp=100*(x['accuracy']-y['accuracy'])))
 csvwrite('budget_paired.csv',paired)
 summary=dict(ceiling_seconds=ceiling,methods={m:stats([100*r['accuracy'] for r in rows if r['method']==m]) for m in methods},paired={c:stats([r['accuracy_difference_pp'] for r in paired if r['comparison']==c]) for c in sorted({r['comparison'] for r in paired})})
 classes=[]
 for m in methods:
  counts=read(OLD/f'{m}_selection.json')['class_distribution']
  for c,n in enumerate(counts):
   recalls=[]
   for s in seeds:
    confusion=runs[m,s]['history'][-1]['validation']['confusion_matrix']; assert sum(confusion[c])==50
    recalls.append(confusion[c][c]/sum(confusion[c]))
   classes.append(dict(method=m,class_id=c,retained_count=n,mean_final_recall=statistics.mean(recalls)))
 csvwrite('class_retention_recall.csv',classes)
 summary['class_diagnostics']={}
 for m in methods:
  rs=[r for r in classes if r['method']==m]; zero=[r for r in rs if r['retained_count']==0];low=[r for r in rs if r['retained_count']<10]
  summary['class_diagnostics'][m]=dict(min_retained=min(r['retained_count'] for r in rs),max_retained=max(r['retained_count'] for r in rs),zero_retained_class_ids=[r['class_id'] for r in zero],under10_retained_class_count=len(low),zero_retained_mean_recall=None if not zero else statistics.mean(r['mean_final_recall'] for r in zero),under10_mean_recall=None if not low else statistics.mean(r['mean_final_recall'] for r in low))
 near=[]
 for s in seeds:
  for m in methods:
   r=runs[m,s]; h=r['history'][4] if m=='full' else r['history'][-1]
   assert h['steps']==(395 if m=='full' else 400)
   near.append(dict(method=m,seed=s,steps=h['steps'],processed_training_samples=25000,epoch=h['epoch']+1,accuracy=h['validation']['accuracy']))
 csvwrite('near_matched_steps.csv',near)
 summary['near_matched_steps']={m:stats([100*r['accuracy'] for r in near if r['method']==m]) for m in methods}
 summary['near_matched_steps_paired']={f'{a}-{b}':stats([100*(next(r['accuracy'] for r in near if r['method']==a and r['seed']==s)-next(r['accuracy'] for r in near if r['method']==b and r['seed']==s)) for s in seeds]) for a,b in [('el2n','random'),('el2n','full'),('random','full')]}
 if all((OUT/f'full400_{s}_result.json').exists() for s in seeds):
  summary['matched_steps_status']='complete'
  exact=[]
  for s in seeds:
   full=read(OUT/f'full400_{s}_result.json');assert full['complete'] and full['optimizer_steps']==400
   for m in methods:
    r=full if m=='full' else runs[m,s];assert r['optimizer_steps']==400 and r['initialization_sha256']==full['initialization_sha256']
    exact.append(dict(method=m,seed=s,steps=400,processed_samples=r['processed_training_samples'],accuracy=r['history'][-1]['validation']['accuracy']))
  csvwrite('matched_steps.csv',exact);summary['matched_steps']={m:stats([100*r['accuracy'] for r in exact if r['method']==m]) for m in methods}
  summary['matched_steps_paired']={f'{a}-{b}':stats([100*(next(r['accuracy'] for r in exact if r['method']==a and r['seed']==s)-next(r['accuracy'] for r in exact if r['method']==b and r['seed']==s)) for s in seeds]) for a,b in [('el2n','random'),('el2n','full'),('random','full')]}
 else:summary['matched_steps_status']='not_executed_auto_review_rejected'
 write(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
