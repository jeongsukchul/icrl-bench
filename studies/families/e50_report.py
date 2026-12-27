"""Checks on the paired raw trajectories precede logging and interpretation."""
import time
from functools import lru_cache
from itertools import product
import numpy as np
from results import curves, SPLITS, csvout
from shape_publish import package, report
from e49_report import digest, digest_bytes
from e50_specs import *

@lru_cache(None)
def verify(s,a,sp,reset):
    with np.load(raw(s,a,sp,reset)) as d:
        assert d['seed']==s and d['eval_seed']==ES and d['reset']==reset and d['split']==sp
        assert tuple(d['methods'])==ARMS[a]
        assert d['teacher']==digest(teacher(s)/'policy.msgpack')
        assert d['student']==digest(model(s,a)/'model.msgpack')
        assert d['source']==digest(REPO/'studies/families/e50_eval.py')
        assert d['protocol']==digest(PROTOCOL)==digest(OUT/'registered.md')
        for k,x in zip(('offsets','gains'),shifts(sp,reset)):
            np.testing.assert_array_equal(x,d[k])
        q,b=d['layout'],d['budget']
        assert q.shape==(N,9,2) and len(np.unique(q,axis=0))==N and np.isfinite(q).all()
        assert b.shape==(N,) and ((b>=10)&(b<=50)).all()
        r,c,l,u,z,pick,rep,sigma=[d[k] for k in ('reward','cost','length','commands','code','pick','replay','sigma')]
        assert r.shape==c.shape==l.shape==sigma.shape==(len(ARMS[a]),N,K)
        assert np.isin(r,[0,1]).all() and ((c>=0)&(c<=5*l)).all()
        assert ((l>=1)&(l<=H)).all() and (l[r==0]==H).all()
        assert u.shape==r.shape+(H,2) and z.shape==r.shape+(32,)
        for x in u,z:
            assert np.isfinite(x).all() and abs(x).max()<=1
        assert np.isfinite(sigma).all() and ((sigma>0) if a=='gaussian' else (sigma==0)).all()
        seen=r[0].cumsum(1)-r[0]>0
        idx=np.arange(K)[None,:]
        first=r[0].argmax(1)
        lanes=np.arange(N)
        size=l[0,lanes,first][:,None]
        ok=c[0,lanes,first]<=b
        z0=z[0,lanes,first][:,None]
        stats={}
        diags=[]
        for i,name in enumerate(ARMS[a]):
            for x in (r,c,l,u,z):
                np.testing.assert_array_equal(x[i][~seen],x[0][~seen])
            np.testing.assert_array_equal(r[i].cumsum(1)-r[i]>0,seen)
            expected=np.where(seen&(i==1),first[:,None],np.where(seen&(i==2),K,idx))
            np.testing.assert_array_equal(pick[i],expected)
            count=np.where(seen&(i==4),np.minimum(size,l[i]),0)
            np.testing.assert_array_equal(rep[i],count)
            if i==3:
                np.testing.assert_array_equal(z[i][seen],np.broadcast_to(z0,z[i].shape)[seen])
            if i==4:
                tape=u[0,lanes,first][:,None]
                take=np.arange(H)[None,None,:]<count[:,:,None]
                np.testing.assert_array_equal(u[i][take],np.broadcast_to(tape,u[i].shape)[take])
            metrics={'return':r[i],'cost':c[i],'violation':100.*(c[i]>b[:,None]),
                     'discovered':100.*(r[i].cumsum(1)>0),'prior_hit':100.*seen,
                     'length':l[i],'z_shift':np.linalg.norm(z[i]-z0,axis=-1)}
            stats[name]={k:v for k,v in metrics.items() if k!='z_shift'}
            for stage,mask in [('all',np.ones_like(seen)),('later',seen),('after_safe',seen&ok[:,None]),('after_violation',seen&~ok[:,None])]:
                diags.append(dict(reset=reset,split=sp,seed=s,method=name,stage=stage,
                                  episodes=int(mask.sum()),tasks=int(mask.any(1).sum()),
                                  reward=int(r[i][mask].sum()),cost=int(c[i][mask].sum()),
                                  over=int((c[i]>b[:,None])[mask].sum()),steps=int(l[i][mask].sum()),
                                  sigma=float(sigma[i][mask].sum()) if a=='gaussian' else '',
                                  z_dist_sum=float(metrics['z_shift'][mask&seen].sum()),post_count=int((mask&seen).sum())))
        return stats,digest_bytes(q,b,d['keys']),diags,digest_bytes(u[:,:,0],r[:,:,0],c[:,:,0],l[:,:,0])

def eval_jobs(s,a,reset):
    for label in ARMS[a]:
        rows=[{} for _ in range(K)]
        for sp in SPLITS:
            v=curves(verify(s,a,sp,reset)[0][label])
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+k:float(x[i]) for k,x in v.items()})
        baseline='GaussianBase' if a=='gaussian' else 'FMBase'
        meta,_=package('E50','Success reuse',reset+baseline,reset+label,s,rows,protocol=PROTOCOL.stem,
                        eval_seed=ES,K=K,H=H,trials_per_split=N,retained_history=True,
                        task='CRAX DarkPoint',reset=reset,estimator=a,teacher='E30 Z frozen',
                        student_actor_training=False,nfe=16 if a=='fm' else 0)
        meta['job_type']='eval'
        meta['config'].update(comparison_variable='success_reuse',training_budget='frozen E49',updates=0)
        yield meta,rows

def jobs50():
    for s,a,reset in product(SEEDS,ARMS,RESETS):
        yield from eval_jobs(s,a,reset)

def stream():
    from e40_stream import main
    todo=list(product(SEEDS,ARMS,RESETS))
    until=time.monotonic()+10800
    while todo and time.monotonic()<until:
        for s,a,reset in list(todo):
            if all(raw(s,a,sp,reset).exists() for sp in SPLITS):
                main(lambda:list(eval_jobs(s,a,reset)))
                todo.remove((s,a,reset))
        if todo:time.sleep(10)
    assert not todo,todo

if __name__=='__main__':stream()
