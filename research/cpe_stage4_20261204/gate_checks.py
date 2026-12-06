"""Run technical checks on the saved records without executing the model."""
from decimal import Decimal
from itertools import combinations
from watchdog import HERE, RAW, digest, load
from independent_analysis import ARCHIVE, raw_row

TOL = 2e-5


def close(test, reference):
    return abs(test-reference) <= TOL + TOL*abs(reference)


def check_gate():
    paths=[ARCHIVE/'D01.json',*(RAW/f'D01_{s}.json' for s in ('first','repeat','reverse'))]
    checks={}
    for p,q in combinations(paths,2):
        ref,run=load(p),load(q)
        prefix=f'{p.stem}/{q.stem}/'
        def add(key, value):
            checks[prefix+key]=bool(value)
        add('validation_ids',run['val_ids']==ref['val_ids'])
        if 'val_pixel_sha256' in ref:
            add('validation_pixels',run['val_pixel_sha256']==ref['val_pixel_sha256'])
        add('identities',ref['candidates']==run['candidates'] and ref['source_sha256']==run['source_sha256'])
        for field in ('source_restored','branch_point_hashes'):
            add(field,all(run[field][k]==v for k,v in ref[field].items()))
        left,right=raw_row(p),raw_row(q)
        add('metrics',all(close(float(right[k]),float(v)) for k,v in left.items()
                          if isinstance(v,(Decimal,int)) and k!='max_CPE_delta'))
        add('choice_and_order',all(left[k]==right[k] for k in ('selected','correct','fraction')))
        add('independent_CPE',right['max_CPE_delta']<=Decimal('1e-12'))
        updates=[(ref['context_update'],run['context_update'])]
        for name,r in ref['branches'].items():
            b=run['branches'][name]
            add(name+'_ce',len(r['ce'])==len(b['ce'])==256 and all(close(v,w) for v,w in zip(b['ce'],r['ce'])))
            add(name+'_mean',close(b['scores']['ce'],r['scores']['ce']))
            add(name+'_discrete',b['pred']==r['pred'] and b['y']==r['y'])
            add(name+'_restore',b['pre_action']==run['branch_point_hashes'] and b['eval_mode'])
            updates.extend(zip(r['updates'],b['updates'], strict=True))
        add('training_inputs',all(all(a[k]==b[k] for k in ('ids','slots','augment_sha256','denominator','batch_size','learning_rates'))
                                  for a,b in updates))
        if 'targets' in ref['context_update']:
            add('training_targets',all(a['targets']==b['targets'] for a,b in updates))
        add('training_loss',all(close(b['mean_loss'],a['mean_loss']) for a,b in updates))
    return checks


def verify_freeze():
    manifest=HERE/'preregistration.sha256'
    assert digest(manifest)=='56e8ad91985574ac0b07ca326012c9dfe424a73d3b4e2b554395cdf97a6b6b32'
    frozen={}
    for line in manifest.read_text().splitlines():
        expected,name=line.split()
        assert digest(HERE/name)==expected, name
        frozen[name]=expected
    assert set(frozen)=={'build_panel.py','plan.json','VALIDATION_PLAN.md','panel_allocation.json'}
    assert frozen['panel_allocation.json']=='b2494fdb50e5ae846dafd955d8c5f6543b9ca5afedf67ded6954209f9899074a'
    return frozen
