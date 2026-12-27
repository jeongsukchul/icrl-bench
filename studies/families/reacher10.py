"""E113. Ordered Reacher goals with partial progress retained at every reset."""
from types import SimpleNamespace
from prefix_spec import ROOT,REPO,SEEDS,SPLITS,raw,modeldir,out,write,note,digest
import numpy as np
import json,sys,subprocess
E=113
ES=2026122513
SPEC=REPO/'research/protocols/20261220_reacher10.md'
METHODS=('DPT','ASTEROID','Point','Gaussian1','FM1')
D=out(E)
def check():
    assert digest(SPEC)==digest(D/'registered.md')
    for folder in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((folder/f).exists() for f in ('STOP','PAUSE')):raise SystemExit(8)

def libpath(h):
    return ROOT/f'deps/dec20/prefix_reach10_h{h}.so'

def world(sp,h):
    from screen_world import dep
    import dmc_state as dm
    idx=('train',*SPLITS).index(sp)
    n=512 if not idx else 256
    rng=np.random.default_rng(ES+10000*idx)
    theta=rng.uniform(-np.pi,np.pi,(n,10))
    r=np.sqrt(rng.uniform(.15**2 if sp=='OOD' else 0,.195**2,theta.shape))
    goals=np.stack([r*np.cos(theta),r*np.sin(theta)],-1).astype('f')
    starts=np.random.default_rng(ES+10000*idx+23).uniform(-1,1,(n,3,2))
    env=dm.goalmeta(random=0,environment_kwargs=dict(theta=1,radius=1,dense_reward=False,num_goals=10))
    env.reset()
    return SimpleNamespace(d=20,env=env,library=libpath(h),task=goals,starts=starts,
                           progress=np.full((n,3),-1,'i'))

def test():
    check()
    from prefix_physics import reach
    import mujoco
    from pathlib import Path
    mj=Path(mujoco.__file__).parent
    src=Path(__file__).with_name('prefix_reach.c')
    checks=[]
    for h in [300,1000]:
        subprocess.run(['gcc','-shared','-fPIC','-O3','-DCOUNT=10',f'-DHORIZON={h}',
                        '-I'+str(mj/'include'),str(src),str(next(mj.glob('libmujoco.so.*'))),'-lm',
                        '-Wl,-rpath,'+str(mj),'-o',str(libpath(h))],check=True)
        w=world('train',h)
        ix=np.arange(64)
        stream=reach(w,ix,0,h)
        for t in range(h):
            q,a=next(stream)
            assert q.shape==(64,29) and np.isfinite(q).all() and np.isfinite(a).all()
            num=np.rint(q[:,5]*10).astype(int)
            z=q[:,8:28].reshape(64,10,2)
            done=np.arange(10)[None]<num[:,None]
            assert (z[~done]==0).all()
            assert (np.linalg.norm((z*.195-w.task[ix])[done],axis=1)<.050001).all()
            r,y,_=stream.send(a)
        stream.close()
        count=w.progress[ix,0]
        np.testing.assert_array_equal(count==10,y)
        checks.append(dict(h=h,count=float(count.mean()),success=float(y.mean())))
        note(checks[-1])
        if y.mean()>=.5:break
    assert checks[-1]['count']>=5
    write(D/'preflight.json',h=h,tests=checks,lib=digest(libpath(h)),src=digest(src),protocol=digest(SPEC))

class Game10:
    e=E
    protocol=SPEC
    d,a,k,n,ntrain=20,2,3,256,512
    check=staticmethod(check)
    def __init__(self,s):
        self.s=s
        meta=json.loads((D/'preflight.json').read_text())
        self.h=meta['h']
        assert meta['lib']==digest(libpath(self.h)) and meta['protocol']==digest(SPEC)
        self.env={sp:world(sp,self.h) for sp in ('train',*SPLITS)}
    def target(self):return self.env['train'].task.reshape(self.ntrain,self.d)/.195
    def make_roll(self,agent,train,offline=False):
        from prefix_physics import python_roll
        return python_roll(self,agent,train,offline)

def run(s,b):
    from prefix_run import Agent,train,archive,jax
    import time
    assert s in SEEDS and b in METHODS and jax.default_backend()=='gpu' and len(jax.devices())==1
    check()
    g=Game10(s)
    modeldir(E,s).mkdir(exist_ok=True,parents=True)
    data=jax.device_put(archive(g))
    note('archive',s,b,[x.shape for x in data])
    ag=Agent(b,20,2,True,g.k*g.h)
    frozen=train(g,ag,'Full',data,'Fit'+ag.kind,{},True) if ag.est else {}
    params={**train(g,ag,'Full',data,b,frozen),**frozen}
    roll=g.make_roll(ag,False)
    m=b+'Full'
    for sid,sp in enumerate(SPLITS):
        check()
        target=raw(E,s,m,sp)
        if target.exists():continue
        start=time.monotonic()
        r,_,y,l=roll(params,sp,np.arange(g.n),g.k,0,ES+sid)
        w=g.env[sp]
        np.testing.assert_array_equal(w.progress==10,y)
        assert (w.progress>=0).all() and np.isfinite(r).all()
        write(target,seed=s,method=m,eval_seed=ES,split=sp,protocol=digest(SPEC),reward=r,
              success=y,length=l,progress=w.progress,world=w.task,starts=w.starts,seconds=time.monotonic()-start)
        note(s,m,sp,r.sum(1).mean(),y.mean(),w.progress.mean())

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:run(int(sys.argv[1])%100,sys.argv[2])
