import numpy as np
import exposure_report_387 as r
from exposure_gpu_387 import masks

def test_rule():
    d={j+'/SeenOnly-'+m:dict(mean=3.,lo=.01,hi=4.) for j in r.SPLITS for m in ('GaussianMean','FixedUnit','RandomKeep')}
    assert r.decision(d).endswith('supported')
    d['ID/SeenOnly-GaussianMean'].update(mean=-1.,lo=-2.)
    assert r.decision(d).endswith('on hold')
    d['ID/SeenOnly-GaussianMean'].update(mean=-2.2,lo=-3.,hi=-2.01)
    assert r.decision(d).endswith('rejected')
    d['ID/SeenOnly-GaussianMean'].update(mean=0.,lo=-1.9,hi=2.)
    d['OOD/SeenOnly-RandomKeep'].update(mean=2.,hi=3.)
    assert r.decision(d).endswith('on hold')
    d['OOD/SeenOnly-RandomKeep'].update(hi=2.99)
    assert r.decision(d).endswith('rejected')

def test_masks():
    r.parent.verify()
    with np.load(r.parent.FIT) as b:fail=b['failed']
    assert fail.sum()==343
    for seed in r.SEEDS:
        with np.load(r.parent.trained(seed)) as b:
            x={k:b[k] for k in ('batches','flags')}
        x.update(masks(x['batches'],x['flags'],fail,seed))
        r.verify_masks(x,fail,seed)
        print(seed,x['SeenOnly_keep'].sum(),(x['SeenOnly_keep']&x['RandomKeep_keep']).sum())
        x['RandomKeep_keep'][0,0]^=True
        try:r.verify_masks(x,fail,seed)
        except AssertionError:pass
        else:raise AssertionError('altered mask accepted')

def test_worlds():
    used=set()
    targets=set()
    for sp in ['train','ID','OOD']:
        others=[] if sp=='train' else [r.out(i) for i in (*range(312,321),363,364,365,385,386)]
        for d in [r.src.D,*others]:
            with np.load(d/(sp+'.npz')) as a:
                used.update(map(tuple,a['q']))
                targets.update(a['z'])
    for sp in r.SPLITS:
        zs,qs=zip(*(r.inputs(sp,i) for i in range(1024)))
        q=set(map(tuple,qs))
        assert len(q)==256 and not used.intersection(q)
        assert len(set(zs))==1024 and not targets.intersection(zs)
        used.update(q)
    assert len(r.METHODS)==19 and 'ASTEROID' in r.METHODS and 'DPT' in r.METHODS

if __name__=='__main__':
    test_rule();test_masks();test_worlds()
    print('gates, masks, corruption detection and world independence OK')
