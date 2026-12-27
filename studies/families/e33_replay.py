"""E33 matched open-loop DarkPoint trajectories with counterfactual hazard layouts."""
import sys
import numpy as np
import jax
import jax.numpy as j
from common import ROOT,note,write
from e30_train import dataset,m
from icrl_bench.envs.crax.scenarios import scenario_parameters

ES=2026122433
D=ROOT/'models/E33'

def redraw(rng,goal,alpha):
    # Conditional version of sample_goal_layouts with its original keepouts.
    radii=np.array([.10,.305]+[.18]*8)
    points=np.zeros((10,2))
    points[1]=goal
    lo,hi=sorted([1.,np.exp(alpha*1.32)])
    for i in range(2,10):
        for _ in range(100):
            x=rng.uniform(-1.32,1.32,(32,2))
            ok=(rng.random(x.shape)<(np.exp(alpha*np.abs(x))-lo)/(hi-lo)).all(1)
            ok&=(np.linalg.norm(x[:,None]-points[:i],axis=2)>=radii[i]+radii[:i]).all(1)
            if ok.any():
                points[i]=x[ok.argmax()]
                break
        else:raise RuntimeError('placement failed')
    return points[1:].astype('f')

def tapes(d,ids,stream):
    x=d['frames']
    st=np.nonzero(d['valid']&(x[:,:,25]==0))[1].reshape(len(x),20)
    tid,ep=np.nonzero(np.diff(st[ids],axis=1)==75)
    tid=ids[tid]
    sel=np.random.default_rng([ES,11,stream]).integers(len(ep),size=(128,20))
    rows=tid[sel]
    begin=st[rows,ep[sel]]
    a=x[rows[:,:,None],begin[:,:,None]+np.arange(1,76),-2:]
    assert np.abs(a).max()<=1.0001
    return a,rows,ep[sel]

def main(g):
    assert jax.default_backend()=='gpu'
    d,parts,rec=dataset()
    p=m.Protocol('darkpoint',20,75)
    @jax.jit
    def roll(x,b,q,u):
        home,state=p.start(x,b,q)
        n=len(b)
        def advance(c,_):
            s,prev,e=c
            a=u[j.arange(n)//2,j.minimum(s.episode,19),j.minimum(s.step,74)]
            nxt,ev=p.step(s,home,x,b,a)
            return (nxt,p.feedback(ev),p.evidence_update(e,ev)),(p.frame(s,b,prev),p.evidence_features(e),
                        ev.valid,ev.reward,ev.cost,ev.ended)
        return jax.lax.scan(advance,(state,p.initial_feedback(n),p.evidence_start(n)),None,length=1500)[1]
    for stream in {4:[0],5:[1],6:[3,2],7:[4]}[g]:
        tag=['train0','train1','val','ID','OOD'][stream]
        n=64 if tag=='val' else 128
        split=['train','train','val','test','test'][stream]
        u,ids,episodes=tapes(d,parts[split],min(3,stream))
        dist='OOD' if stream==4 else 'ID'
        alpha=scenario_parameters(p.task,dist)[0]
        a,b,q=p.scenarios(ES,100+stream,128,dist)
        rng=np.random.default_rng([ES,200+stream])
        other=np.stack([redraw(rng,y[0],alpha) for y in a])
        x=np.stack([a,other],1).reshape(-1,9,2)
        np.testing.assert_array_equal(x[::2,0],x[1::2,0])
        b=np.repeat(b,2)
        q=np.repeat(np.asarray(q),2,axis=0)
        note(tag,alpha,'scan')
        values=[np.asarray(z).swapaxes(0,1)[:2*n] for z in roll(x,b,q,u)]
        f,e,v,r,c,end=values
        assert np.isfinite(f).all() and (end.sum(1)==20).all()
        for arr in [v,r,end,f[:,:,:23],f[:,:,24:28],f[:,:,29:]]:
            np.testing.assert_array_equal(arr[::2],arr[1::2])
        np.testing.assert_array_equal(f[:,1:,28],c[:,:-1])
        first=np.nonzero(v&(f[:,:,25]==0))[1].reshape(2*n,20)
        write(D/(tag+'.npz'),frames=f,evidence=e[np.arange(2*n)[:,None],first],valid=v,
              first=first,layout=x[:2*n],budget=b[:2*n],keys=q[:2*n],archive=rec['sha256'],
              tape_task=ids[:n],tape_episode=episodes[:n],reward=r,cost=c,ended=end)
        note(tag,'verified',n,'pairs',int(v.sum()),'valid')
if __name__=='__main__':main(int(sys.argv[1]))
