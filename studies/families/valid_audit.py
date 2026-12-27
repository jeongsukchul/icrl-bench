"""Cross-arm replay, independent numerical spot checks and E159 sensitivity."""
import time
from flax.serialization import msgpack_restore
from valid_spec import *


def check_scores(d,net,third='Robust'):
    for lane,k,a in [(11,1,0),(101,9,1),(205,19,-1)]:
        mask=np.arange(75)<d['length'][lane,:k,None]
        evt=d['events'][lane,:k][mask]
        xy=evt[:,:4]
        z=d['draws'][lane,k,a]
        h=z[2:].reshape(8,2)
        close=h[((xy[:,None,2:]-h)**2).sum(-1).argmin(1)]
        scores=[]
        for i,c in enumerate((np.broadcast_to(z[:2],close.shape),close)):
            x=np.column_stack((xy,c)).astype(float)
            for j in range(3):
                w=net[str(i)]['params'][f'Dense_{j}']
                x=x@w['kernel']+w['bias']
                if j<2:x=x.clip(0)
            bce=np.logaddexp(0,(1-2*(evt[:,4+i]>0))*x[:,i])
            scores.append([(-np.expm1(-bce)).max(),bce.sum(),
                           -np.logaddexp(np.log(.98)-bce,np.log(.01)).sum()])
        if third=='MinMax':
            for v in scores:v[2]=v[0]
        np.testing.assert_allclose(np.array(scores).T,d['scores'][lane,k,a],rtol=2e-5,atol=5e-5)


def check_block(s,m,n,sp,net):
    old=previous(s,m,n,sp)
    shared=0
    for kind in SUPPORT:
        for rule in RULES:
            f=path(s,(m,n,kind,rule),sp)
            d=read(f)
            check_scores(d,net)
            np.testing.assert_allclose(d.get('unconstrained',d['draws'])[:,0],old['draws'][:,0],atol=2e-5,rtol=0)
            if rule=='AllMax':
                base=d
                if kind=='Raw':
                    replay=[np.count_nonzero((d['selected']!=old['selected']).any(-1)),
                            *(np.count_nonzero(d[k]!=old[k]) for k in ('reward','cost','length')),
                            (d['reward'].astype(float)-old['reward']).sum(1).mean(),
                            (d['cost'].astype(float)-old['cost']).mean(),
                            ((d['cost']>d['budget'])*100-(old['cost']>old['budget'])*100).mean()]
                    original=d['draws'][:,0].copy()
                else:np.testing.assert_array_equal(original,d['unconstrained'][:,0])
                continue
            common=(d['selected']==base['selected']).all(-1).cumprod(1).astype(bool)
            before=np.column_stack([np.ones(256,bool),common[:,:-1]])
            assert common[:,0].all()
            shared+=int(before.sum())
            for key in ['draws','scores','indices']+(['unconstrained'] if kind=='Valid' else []):
                np.testing.assert_array_equal(d[key][before],base[key][before])
            for key in ('reward','cost','length','events'):
                np.testing.assert_array_equal(d[key][common],base[key][common])
    return [s,m,n,sp,shared,*replay]


if __name__=='__main__':
    guard()
    nets={s:msgpack_restore((modeldir(159,s)/'FitEvidence.msgpack').read_bytes()) for s in SEEDS}
    todo=list(product(SEEDS,ESTIMATORS,NS,SPLITS))
    audit=[]
    end=time.monotonic()+12000
    while todo:
        assert time.monotonic()<end
        for s,m,n,sp in todo.copy():
            if not all(path(s,(m,n,k,r),sp).with_suffix('.sha').exists() for k,r in product(SUPPORT,RULES)):continue
            line=check_block(s,m,n,sp,nets[s])
            audit.append(line)
            print(*line,flush=True)
            todo.remove((s,m,n,sp))
        if todo:time.sleep(10)
    (D/'audit.json').write_text(json.dumps(audit,allow_nan=False))
