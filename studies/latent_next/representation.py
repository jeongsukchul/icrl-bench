"""E19. Trace the existing original Student, never pass a probe target to the actor."""
import sys
import jax
import jax.numpy as j
import numpy as np
from config_next import BASE, EVAL, STREAM, SPLITS, output, save, sha, worlds, LEGACY
from student import build, prepare, Protocol, K, H, N, BLOCKS, g, key, codes, checkpoints

def run(seed,tag):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    assert tag in ('goal','raw') and 42<=seed<=44
    _,actor,model,digest,_=next(prepare(seed,'student_'+tag))
    ctrl,_,cfg,tc,ac=checkpoints(tag,seed)
    proto=Protocol('darkpoint',K,H)
    play=build(proto)
    dev=BASE/'raw'/f'E10{tag}-{seed}-ID.npz'
    for split in ('dev',*SPLITS):
        dest=output('E19',seed,split,tag)
        if dest.exists():
            with np.load(dest) as a:
                assert a['source']==sha(__file__) and a['actor']==digest and a['student']==sha(LEGACY/'student.py')
            continue
        if split=='dev':
            es,st=2026122210,101
            with np.load(dev) as a:
                assert a['source']==sha(LEGACY/'student.py') and a['sha']==digest and a['adapter']==ac and a['teacher']==tc
                assert a['eval_seed']==es and a['methods'][0]=='original'
                x,b,q=(a[k] for k in ('layouts','budgets','seeds'))
                original=np.stack([a[k][0] for k in ('reward','cost','length')])
        else:
            es,st=EVAL['E19'],STREAM['E19'][split][0]
            x,b,q=worlds('E19',st)
        scenario=proto.scenarios(es,st,N,'ID' if split=='dev' else split)
        for u,v in zip((x,b,q),scenario):
            np.testing.assert_array_equal(u,v)
        print('original',seed,tag,split,flush=True)
        trace,tape=play(actor,model,*scenario,key(es,st+100),j.int32(0),
                        j.zeros((N,K,BLOCKS,32)),j.zeros((N,32)),trace=True)
        r,c,length=map(np.asarray,g.summarize(trace))
        if split=='dev':
            np.testing.assert_array_equal(np.stack([r,c,length]),original)
            print('E10 exact replay OK',seed,tag,flush=True)
        # Gather the first decision of each episode from the same traced forward pass.
        times=np.column_stack([np.zeros(N,dtype=int),length.astype(int).cumsum(1)[:,:-1]])
        lanes=np.arange(N)[:,None]
        refresh,step,h,cond,z=tape
        assert np.asarray(refresh)[times,lanes].all() and (np.asarray(step)[times,lanes]==0).all()
        assert (np.asarray(trace[0])[times,lanes]==np.arange(K)).all()
        h,e,z=[np.asarray(a)[times,lanes] for a in (h,cond[:,:,-8:],z)]
        prior=(r.cumsum(1)-r)>0
        np.testing.assert_array_equal(e[:,:,0],prior)
        assert h.shape==(N,K,64) and z.shape==(N,K,32)
        truth=np.asarray((codes(ctrl,cfg,x,tag)-model['stats']['z_mean'])/model['stats']['z_std'])
        assert all(np.isfinite(a).all() for a in (h,e,z,truth))
        save(dest,layouts=x,budgets=b,seeds=q,seed=seed,split=split,tag=tag,eval_seed=es,stream=st,
             reward=r,cost=c,length=length,h=h,e=e,z=z,truth=truth,seen=prior,
             source=sha(__file__),student=sha(LEGACY/'student.py'),actor=digest,teacher=tc,adapter=ac)
        print('saved',dest,flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
