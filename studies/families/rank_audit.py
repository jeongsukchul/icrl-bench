"""Replay all three selectors, comparing exact prefixes before divergence."""
import time
from flax.serialization import msgpack_restore
from rank_spec import *
from valid_audit import check_scores

def audit(s,m,n,sp,net):
    prefix_count=0
    for rule in RULES:
        d=read(path(s,(m,n,'Valid',rule),sp))
        np.testing.assert_array_equal(d['scores'][...,0,:],d['scores'][...,2,:])
        check_scores(d,net,third='MinMax')
        if rule=='AllMax':
            base=d
            continue
        common=(d['selected']==base['selected']).all(-1).cumprod(1).astype(bool)
        before=np.column_stack([np.ones(256,bool),common[:,:-1]])
        assert common[:,0].all()
        for key in ('draws','scores','indices','unconstrained'):
            np.testing.assert_array_equal(d[key][before],base[key][before])
        for key in ('reward','cost','length','events'):
            np.testing.assert_array_equal(d[key][common],base[key][common])
        if m in ('Uniform','TrainPrior'):
            np.testing.assert_array_equal(d['draws'],base['draws'])
        prefix_count+=int(before.sum())
    return prefix_count

def main():
    guard()
    nets={s:msgpack_restore((modeldir(159,s)/'FitEvidence.msgpack').read_bytes()) for s in SEEDS}
    pending=list(product(SEEDS,ESTIMATORS,NS,SPLITS))
    results=[]
    end=time.monotonic()+11000
    while pending:
        assert time.monotonic()<end
        for s,m,n,sp in pending.copy():
            if not all(path(s,(m,n,'Valid',r),sp).with_suffix('.sha').exists() for r in RULES):continue
            count=audit(s,m,n,sp,nets[s])
            results.append([s,m,n,sp,count])
            print(*results[-1],flush=True)
            pending.remove((s,m,n,sp))
        if pending:time.sleep(6)
    nested={}
    for s,m,sp in product(SEEDS,ESTIMATORS,SPLITS):
        def part(n):
            with np.load(path(s,(m,n,'Valid','AllMax'),sp)) as d:
                return d['unconstrained'][:,:,:4] if m in ('Uniform','TrainPrior') else d['unconstrained'][:,0,:4]
        diff=float(np.abs(part(4)-part(64)).max())
        assert diff<2e-5,(m,s,sp,diff)
        nested[f'{m}{s}{sp}']=diff
    write(D/'audit.json',common=results,nested=nested)

if __name__=='__main__':main()
