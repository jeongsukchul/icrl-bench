"""Post-hoc decomposition of registered ties using the stored AllMax histories."""
import time
from rank_spec import *
from matched_report import row,table

def tally(f):
    with np.load(f) as d:
        z=d['draws'][:,1:]
        v=d['scores'][:,1:,:,2,:]
        idx=d['indices'][:,1:,2,:]
    goal=np.take_along_axis(z[...,:2],idx[...,0,None,None],axis=2)
    hazards=z[...,2:].reshape(*z.shape[:-1],8,2)
    ok=(((hazards-goal[...,None,:])**2).sum(-1)>=(.485/1.5)**2).all(-1)
    counts=[]
    for j,(x,e) in enumerate([(z[...,:2],v[...,0]),(z[...,2:],np.where(ok,v[...,1],np.inf))]):
        mn=e.min(-1)
        ix=e.argmin(-1)
        np.testing.assert_array_equal(ix,idx[...,j])
        chosen=np.take_along_axis(x,ix[...,None,None],axis=2)
        ties=e==mn[...,None]
        multi=ties.sum(-1)>1
        distinct=(ties & (x!=chosen).any(-1)).any(-1)
        assert not (distinct&~multi).any()
        counts.append([a.mean()*100 for a in [multi,multi&~distinct,distinct&(mn==1),distinct&(mn!=1)]])
    return np.array(counts)

def main():
    pending=list(product(SPLITS,ESTIMATORS,NS,SEEDS))
    records={}
    end=time.monotonic()+7200
    while pending:
        assert time.monotonic()<end
        for sp,m,n,s in pending.copy():
            f=path(s,(m,n,'Valid','AllMax'),sp)
            if not f.with_suffix('.sha').exists():continue
            records[sp,m,n,s]=tally(f)
            pending.remove((sp,m,n,s))
        if pending:time.sleep(5)
    rows=table('Split|Distribution|N|Axis|Minimum tie %|Same coordinates only %|Different coordinates·error 1 %|Different coordinates·error below 1 %')
    for sp in SPLITS:
        for m,n in (*BLOCKS,('mean',4),('mean',64)):
            array=np.mean([v for (split,head,num,s),v in records.items() if split==sp and n==num and m in (head,'mean')],0)
            np.testing.assert_allclose(array[:,0],array[:,1:].sum(1))
            for t,a in zip(('goal','hazard'),array):rows.append(row(sp,m,n,t,*a))
    (D/'ties.md').write_text('\n'.join(['# E161 · post-hoc decomposition of MinMax ties','','Seeds 42·43·44, evaluation 2026123161, 256 maps each for ID and OOD, K20 H75 history kept. The denominator is all prefixes of episodes 2~20 visited by AllMax. Hazard scores count only candidates compatible with the goal chosen by MinMax. Whether coordinates are the same is judged by the order and values stored after correction. The three columns after the tie are mutually exclusive. A rounded maximum error of 1 is not evidence that the candidates were equally wrong. The causal contribution of ties to the rollout effect cannot be established from this table.','',*rows])+'\n')
if __name__=='__main__':main()
