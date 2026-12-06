"""Offline audit of two recorded live arms."""
from math import fsum, isfinite

def inputs(update):
    return {k:update[k] for k in ('ids','targets','slots','augment_sha256','batch_size','denominator','learning_rates')}

def compare(f,r):
    checks={}
    def check(name,value):
        checks[name]=bool(value)
    for key in ('source_sha256','source','branch_point','pixels','candidates','selected','order'):
        check(key,f[key]==r[key])
    check('context_inputs',inputs(f['context'])==inputs(r['context']))
    metrics={}
    for label,record in [('F',f),('R',r)]:
        row=record['result']
        order=[n for n in record['order'] if label=='F' or n!='full']
        check(label+'_order',list(record['branches'])==list(row['branches'])==row['executed_branches']==row['plan']['planned_branches']==order)
        check(label+'_selected',row['selected']==record['selected'] and row['selected_id']==record['candidates'][row['selected']]['id'])
        expected=[['restore','context',0],['update','context',128]]
        for n in order:
            expected.extend([['restore',n,0],['update',n,128 if n=='full' else 127],['update',n,128],['update',n,128],['validate',n,256]])
            check(label+'_'+n+'_start',record['branches'][n]['pre_action']==record['branch_point'])
        check(label+'_backend_calls',expected==record['calls'])
        counts={k:v for k,v in row['costs'].items() if k in ('optimizer_updates','processed_samples','validation_samples')}
        observed=dict(optimizer_updates=sum(k=='update' for k,_,v in record['calls']),
            processed_samples=sum(v for k,_,v in record['calls'] if k=='update'),
            validation_samples=sum(v for k,_,v in record['calls'] if k=='validate'))
        check(label+'_workflow_counts',counts==observed)
        metrics[label]=observed
    arrays={}
    for branch in ('omit_A','omit_B'):
        a,b=f['branches'][branch],r['branches'][branch]
        ia,ib=a['validation_ids'],b['validation_ids']
        check(branch+'_ids',ia==ib and len(ia)==len(set(ia))==256)
        check(branch+'_inputs',[inputs(x) for x in a['updates']]==[inputs(x) for x in b['updates']])
        check(branch+'_targets',a['y']==b['y'])
        check(branch+'_pixels',a['val_pixel_sha256']==b['val_pixel_sha256']==f['pixels'])
        check(branch+'_eval',a['eval_mode'] and b['eval_mode'])
        assert len(ia)==len(a['ce']) and len(ib)==len(b['ce'])
        mapping=dict(zip(ib,b['ce']))
        differences=[abs(v-mapping[i]) for i,v in zip(ia,a['ce'])]
        violations=sum(not isfinite(delta) or delta>2e-5+2e-5*abs(v) for delta,v in zip(differences,a['ce']))
        check(branch+'_images',violations==0)
        delta=abs(a['scores']['ce']-b['scores']['ce'])
        check(branch+'_means',delta<=2e-5)
        for data,rec in [(a,f),(b,r)]:
            check(rec['key']+'_'+branch+'_endpoint',rec['result']['L_'+branch]==data['scores']['ce'] and
                  abs(fsum(data['ce'])/len(data['ce'])-data['scores']['ce'])<1e-12)
        arrays[branch]=dict(images=len(differences),max_abs=max(differences),violations=violations,endpoint_abs=delta)
    x,y=f['result'],r['result']
    shared={}
    for k,tol in [('G_rule',2e-5),('G_oracle',2e-5),('regret',4e-5),('absolute_choice_difference',4e-5)]:
        shared[k]=abs(x[k]-y[k])
        check(k,shared[k]<=tol)
    for k in ('selected_id','oracle_choice','correct','fraction'):
        check(k,x[k]==y[k])
    def sign(v):
        return (v>0)-(v<0)
    check('sign',sign(x['G_rule'])==sign(y['G_rule']))
    for k in ('L_full','O_A','O_B','R','O_oracle','O_selected'):
        check('unavailable_'+k,y[k] is None and isfinite(x[k]))
    return dict(passed=all(checks.values()),checks=checks,images=arrays,counts=metrics,shared_metric_abs=shared,
                near_tie=any(v['absolute_choice_difference']<=4e-5 for v in (x,y)),
                gain_sign=[sign(v['G_rule']) for v in (x,y)])

def audit_arm(record,plan,h):
    """Validate each arm independently, including reference-dependent endpoints."""
    row=record['result']
    names=[n for n in record['order'] if plan=='F' or n!='full']
    req=['L_full','G_rule'] if plan=='F' else ['G_rule']
    full=record['branches'].get('full')
    checks=dict(request=row['plan']['requested_metrics']==req,branch_order=names==row['executed_branches']==list(record['branches'])==row['plan']['planned_branches'],
                horizon=row['scientific_horizon']==2+h,identity=row['decision_id']==record['decision'],
                selection=row['selected']==record['selected'] and row['selected_id']==record['candidates'][row['selected']]['id'])
    calls=[['restore','context',0],['update','context',128]]
    for n in names:
        br=record['branches'][n]
        action_size=128 if n=='full' else 127
        calls += [['restore',n,0],['update',n,action_size]] + [['update',n,128]]*h + [['validate',n,256]]
        checks[n+'_isolated']=br['pre_action']==record['branch_point']
        checks[n+'_val']=br['validation_ids']==record['val_ids'] and len(set(record['val_ids']))==256 and br['y']==record['val_y'] and br['eval_mode'] and br['val_pixel_sha256']==record['pixels']
        checks[n+'_ce']=len(br['ce'])==256 and all(isfinite(x) and x>=0 for x in br['ce']) and abs(fsum(br['ce'])/256-br['scores']['ce'])<1e-12 and br['scores']['ce']==row['L_'+n]==row['branches'][n]['mean_ce']
        checks[n+'_updates']=len(br['updates'])==1+h and all(u['denominator']==u['batch_size']==len(u['ids']) for u in br['updates'])
        if full:
            omit=None if n=='full' else record['candidates'][n[-1]]['id']
            for j,(u,ref) in enumerate(zip(br['updates'],full['updates'],strict=True)):
                keep=[i for i,v in enumerate(ref['ids']) if j or v!=omit]
                checks[f'{n}_transform_{j}']=all(u[k]==[ref[k][i] for i in keep] for k in ('ids','slots','targets','augment_sha256')) and u['learning_rates']==ref['learning_rates']
    checks['physical_calls']=calls==record['calls']
    for k,v in dict(optimizer_updates=1+len(names)*(h+1),processed_samples=128+len(names)*128*(h+1)-2,validation_samples=len(names)*256).items():
        checks[k]=v==row['costs'][k]
    fields=('L_full','O_A','O_B','R','O_oracle','O_selected')
    if plan=='F':
        a=row['L_omit_A']-row['L_full']
        b=row['L_omit_B']-row['L_full']
        checks['reference_values']=[row[k] for k in fields[1:]]==[a,b,(a+b)/2,min(a,b),a if row['selected']=='A' else b]
    else:
        checks['nulls']=all(row[k] is None for k in fields)
    return checks
