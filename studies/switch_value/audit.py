"""Post-hoc branch audit. None of these statistics is used for selection."""
import sys
import numpy as np
from score import load, csvfile, ROOT, METHODS, SEEDS

def audit(exp):
    rows=[]
    if exp=='E15':
        mask=np.load(ROOT.parent/'alchemy_p9_1216/control.npz')['mask']
    for sp in ['ID','OOD']:
        for s in SEEDS:
            t=load(exp,s,sp)
            a=np.load(ROOT/'reports'/exp/f'{s}-{sp}.npz')
            d=t['r'][1]-t['r'][0]
            ret=d.sum(-1)
            p=dict(zip(METHODS,a['prob']))
            for m in [m for m in METHODS if m.endswith('25')]:
                assert np.isclose(p[m].sum(),len(ret)/4)
            fail=(t['r'][0,:,:5]<15 if exp=='E15' else t['r'][0,:,:5]<=0)
            for m in ['stay','always','random25','fail25','value25']:
                expected=t['r'][0].sum(1).mean()+(p[m]*ret).mean()
                import csv
                with (ROOT/'reports'/exp/'summary.csv').open() as f:
                    ref=next(v for v in csv.DictReader(f) if v['split']==sp and v['method']==m and v['seed']==str(s))
                assert np.isclose(float(ref['cumulative_return']),expected)
                if exp=='E13':
                    c=t['cost']
                    vio=c>t['budget'][None,:,None]
                    weighted=np.average(np.column_stack([1-p[m],p[m]])*vio.mean(-1).T,axis=0).sum()
                    assert np.isclose(float(ref['cumulative_violation']),weighted*100)
            r=dict(split=sp,seed=s,always_minus_stay=ret.mean(),immediate=d[:,5].mean(),
                   later=d[:,6:].sum(1).mean(),positive=(ret>0).mean(),negative=(ret<0).mean(),
                   correlation=np.corrcoef(ret,a['value'])[0,1],all_five_failed=fail.all(1).mean(),
                   risk_fail_max_diff=np.abs(p['risk25']-p['fail25']).max())
            if exp=='E15':
                # Episode 7's pre-choice set is the public history state after action 6.
                sets=mask[t['index'][:,:,6]].astype(bool)
                same=(sets[0]==sets[1]).all(1)
                assert (d[same,6:]==0).all()
                size=sets.sum(2)
                count=size[1]-size[0]
                changed=t['action'][0,:,5]!=t['action'][1,:,5]
                assert (d[~changed]==0).all()
                r.update(sixth_action_changed=changed.mean(),evidence_changed=(~same).mean())
                for name,m in [('smaller',count<0),('equal_size_distinct',(count==0)&~same),('larger',count>0)]:
                    r[name+'_share']=m.mean()
                    r[name+'_contribution']=d[m,6:].sum()/len(m)
                assert np.isclose(sum(v for k,v in r.items() if k.endswith('_contribution')),r['later'])
            rows.append(r)
    csvfile(ROOT/'reports'/exp/'diagnostics.csv',rows)
    for sp in ['ID','OOD']:
        print(exp,sp,{k:round(float(np.mean([v[k] for v in rows if v['split']==sp])),4) for k in rows[0] if k not in ['split','seed']})
if __name__=='__main__':
    for e in sys.argv[1:]:audit(e)
