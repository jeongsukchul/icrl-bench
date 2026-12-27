"""E118. Ordered Reacher goals with partial progress retained at every reset."""
from types import SimpleNamespace
from prefix_spec import ROOT,REPO,SEEDS,SPLITS,raw,modeldir,out,write,note,digest
import numpy as np
import json,sys,subprocess
E=118
ES=2026122518
SPEC=REPO/'research/protocols/20261220_reacher5.md'
METHODS=('DPT','ASTEROID','Point','Gaussian1','FM1')
D=out(E)
def check():
    assert digest(SPEC)==digest(D/'registered.md')
    for folder in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((folder/f).exists() for f in ('STOP','PAUSE')):raise SystemExit(8)

def libpath(h):
    return ROOT/f'deps/dec20/prefix_reach5_h{h}.so'

def world(sp,h):
    from screen_world import dep
    import dmc_state as dm
    idx=('train',*SPLITS).index(sp)
    n=512 if not idx else 256
    rng=np.random.default_rng(ES+10000*idx)
    theta=rng.uniform(-np.pi,np.pi,(n,5))
    r=np.sqrt(rng.uniform(.15**2 if sp=='OOD' else 0,.195**2,theta.shape))
    goals=np.stack([r*np.cos(theta),r*np.sin(theta)],-1).astype('f')
    starts=np.random.default_rng(ES+10000*idx+23).uniform(-1,1,(n,3,2))
    env=dm.goalmeta(random=0,environment_kwargs=dict(theta=1,radius=1,dense_reward=False,num_goals=5))
    env.reset()
    return SimpleNamespace(d=10,env=env,library=libpath(h),task=goals,starts=starts,
                           progress=np.full((n,3),-1,'i'))

def test():
    check()
    from prefix_physics import reach
    import mujoco
    from pathlib import Path
    mj=Path(mujoco.__file__).parent
    src=Path(__file__).with_name('prefix_reach.c')
    checks=[]
    for h in [300]:
        subprocess.run(['gcc','-shared','-fPIC','-O3','-DCOUNT=5',f'-DHORIZON={h}',
                        '-I'+str(mj/'include'),str(src),str(next(mj.glob('libmujoco.so.*'))),'-lm',
                        '-Wl,-rpath,'+str(mj),'-o',str(libpath(h))],check=True)
        w=world('train',h)
        ix=np.arange(64)
        stream=reach(w,ix,0,h)
        for t in range(h):
            q,a=next(stream)
            assert q.shape==(64,19) and np.isfinite(q).all() and np.isfinite(a).all()
            num=np.rint(q[:,5]*5).astype(int)
            z=q[:,8:18].reshape(64,5,2)
            done=np.arange(5)[None]<num[:,None]
            assert (z[~done]==0).all()
            assert (np.linalg.norm((z*.195-w.task[ix])[done],axis=1)<.050001).all()
            r,y,_=stream.send(a)
        stream.close()
        count=w.progress[ix,0]
        np.testing.assert_array_equal(count==5,y)
        checks.append(dict(h=h,count=float(count.mean()),success=float(y.mean())))
        note(checks[-1])
        if y.mean()>=.5:break
    assert checks[-1]['success']>=.5
    write(D/'preflight.json',h=h,tests=checks,lib=digest(libpath(h)),src=digest(src),protocol=digest(SPEC))

class Game5:
    e=E
    protocol=SPEC
    d,a,k,n,ntrain=10,2,3,256,512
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

TRAIN=('TrainCurrent','TrainTruth')
KINDS=('FM','Gaussian','Point')
JOBS=TRAIN+('FM1','Gaussian1','Point','ASTEROID','DPT')+tuple('Use'+k for k in KINDS)
def outputs(b):
    if b in TRAIN:return [b]
    if b in METHODS:return [b+'Full']
    return [m+b[3:] for m in ('Current','Shift','All')]+(['Zero'] if b=='UsePoint' else [])

def run(s,b):
    from prefix_run import Agent,train,archive,jax,j,load_model,key
    from prefix_physics import reach
    import time
    assert s in SEEDS and b in JOBS and jax.default_backend()=='gpu' and len(jax.devices())==1
    check()
    g=Game5(s)
    path=modeldir(E,s)
    path.mkdir(exist_ok=True,parents=True)
    class Known(Agent):
        def training_codes(self,q,z):
            if b=='TrainCurrent':
                slot=j.clip(j.rint(q[:,5]*5).astype(j.int32),0,4)
                z=j.tile(z.reshape(-1,5,2)[j.arange(len(q)),slot],(1,5))
            return z[:,None]
        def act(self,p,st,q,rng,ep,mode):
            code=self.training_codes(q,p['truth'])
            mask=j.arange(self.length)[None]<st[1][:,None]
            return self.policy.apply(p['policy'],st[0],mask,q,code),(st[3],st[4])
    class Select(Agent):
        def act(self,p,st,q,rng,ep,mode):
            mem,n,_,blank,_=st
            mask=j.arange(self.length)[None]<n[:,None]
            k,_=jax.random.split(rng)
            eps=jax.random.normal(k,blank.shape)
            z=self.est.apply(p['est'],mem[:,:,32:],mask,k,1,noise=eps)
            slot=j.clip(j.rint(q[:,5]*5).astype(j.int32),0,4)
            pair=z.reshape(-1,5,2)[j.arange(len(q)),(slot+(mode==1))%5]
            code=j.where(mode==2,z,j.tile(pair[:,None,:],(1,1,5)))
            code=j.where(mode==3,j.zeros_like(code),code)
            return self.policy.apply(p['policy'],mem[:,:,:32],mask,q,code),(eps,z)
    if b.startswith('Use'):
        ag=Select(b[3:],10,2,True,900)
        frozen=load_model(path/('Fit'+ag.kind+'Full.msgpack'),SPEC)
    else:
        data=jax.device_put(archive(g))
        if b in TRAIN:
            ag=Known('DPT',10,2,True,900)
            p=train(g,ag,'',data,b,{})
        else:
            ag=Agent(b,10,2,True,900)
            frozen=train(g,ag,'Full',data,'Fit'+ag.kind,{},True) if ag.est else {}
            p={**train(g,ag,'Full',data,b,frozen),**frozen}
    act=jax.jit(ag.act)
    update=jax.jit(ag.update,donate_argnums=(1,))
    n=g.n
    for mode,m in enumerate(outputs(b)):
        if b.startswith('Use'):
            name='TrainTruth' if mode==2 else 'TrainCurrent'
            p={**load_model(path/(name+'.msgpack'),SPEC),**frozen}
        for sid,sp in enumerate(SPLITS):
            check()
            target=raw(E,s,m,sp)
            if target.exists():continue
            start=time.monotonic()
            w=g.env[sp]
            w.progress[:]=-1
            if b in TRAIN:p={**p,'truth':j.asarray(w.task.reshape(n,10)/.195)}
            else:assert 'truth' not in p
            st=ag.init(n)
            r,effort,post,bonus,after=np.zeros((5,n,g.k))
            slots=np.zeros((n,900),'i')
            z=[]
            for ep in range(g.k):
                stream=reach(w,np.arange(n),ep,g.h)
                for t in range(g.h):
                    i=ep*g.h+t
                    q,_=next(stream)
                    u,draw=act(p,st,q,key(ES+sid,i),ep,mode)
                    a=np.asarray(u)
                    assert np.isfinite(a).all()
                    slots[:,i]=np.rint(5*q[:,5])
                    if ag.est:z.append(np.asarray(draw[1])[:,0])
                    earned,hit,gate=stream.send(a)
                    cost=.01*np.square(a.astype(float)).sum(-1)
                    done=slots[:,i]==5
                    r[:,ep]+=earned
                    effort[:,ep]+=cost
                    bonus[:,ep]+=earned+cost
                    post[:,ep]+=(earned+cost)*done
                    after[:,ep]+=done
                    token=np.c_[q,a,np.full(n,t==g.h-1),earned].astype('f')
                    st=update(p,st,ep,token,j.ones(n,bool),gate,draw)
                stream.close()
                np.testing.assert_equal(hit,w.progress[:,ep]==5)
            assert np.all(np.asarray(st[1])==900)
            write(target,seed=s,method=m,eval_seed=ES,split=sp,protocol=digest(SPEC),reward=r,
                  success=w.progress==5,length=np.full_like(w.progress,g.h),progress=w.progress,world=w.task,
                  starts=w.starts,slots=slots,effort=effort,post=post,bonus=bonus,after=after,
                  estimates=np.stack(z,1) if z else np.empty(0),seconds=time.monotonic()-start)
            note(s,m,sp,r.sum(1).mean(),w.progress.mean(),time.monotonic()-start)

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:run(int(sys.argv[1])%100,sys.argv[2])
