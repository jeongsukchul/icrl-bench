"""Matched evaluation worlds. Frozen tasks retain their original public observations."""
import numpy as np
import jax
import jax.numpy as j
from pathlib import Path
from types import SimpleNamespace
from prefix_world import Game,key
from parity_spec import TASK,REACH,splits,ROOT,out,write
import subprocess

class Ordered(Game):
    e,a,k,n,ntrain,paper=86,2,3,128,128,True
    def __init__(self,i,s):
        from screen_world import dep
        import dmc_state as dm
        self.s=s
        count=REACH[i]
        self.h=TASK[i][3]
        self.d=2*count
        self.env={};self.sets={}
        self.library=ROOT/f'deps/reach{i}.so'
        for b,sp in enumerate(('train','ID','OOD')):
            # Same goals and starts for both timing conditions.
            rng=np.random.default_rng([2026124180,count,b])
            theta=rng.uniform(-np.pi,np.pi,(self.n,count))
            r=np.sqrt(rng.uniform(.15**2 if sp=='OOD' else 0,.195**2,theta.shape))
            goals=np.stack([r*np.cos(theta),r*np.sin(theta)],-1).astype('f')
            starts=rng.uniform(-1,1,(self.n,self.k,2))
            env=dm.goalmeta(random=0,environment_kwargs=dict(theta=1,radius=1,dense_reward=False,num_goals=count))
            env.reset()
            self.env[sp]=SimpleNamespace(d=self.d,env=env,library=self.library,task=goals,starts=starts,progress=np.full((self.n,3),-1,'i'))
            self.sets[sp]=dict(world=goals,starts=starts)
    def target(self):return self.env['train'].task.reshape(self.ntrain,self.d)/.195

def verify_reach(i):
    from prefix_physics import reach
    g=Ordered(i,42)
    import mujoco
    mj=Path(mujoco.__file__).parent
    subprocess.run(['gcc','-shared','-fPIC','-O3',f'-DCOUNT={REACH[i]}',f'-DHORIZON={g.h}',
        '-I'+str(mj/'include'),str(Path(__file__).with_name('prefix_reach.c')),str(next(mj.glob('libmujoco.so.*'))),
        '-lm','-Wl,-rpath,'+str(mj),'-o',str(g.library)],check=True)
    for sp in splits(i):
        w=g.env[sp]
        total=np.zeros((g.n,g.k))
        for ep in range(g.k):
            stream=reach(w,np.arange(g.n),ep,g.h)
            for t in range(g.h):
                q,a=next(stream)
                assert np.isfinite(q).all() and np.isfinite(a).all()
                seen=np.arange(REACH[i])<np.rint(q[:,5,None]*REACH[i])
                assert (q[:,8:8+g.d].reshape(g.n,-1,2)[~seen]==0).all()
                r,y,_=stream.send(a)
                total[:,ep]+=r
            stream.close()
            np.testing.assert_array_equal(y,w.progress[:,ep]==REACH[i])
        write(out(i)/f'expert-{sp}.npz',reward=total,success=w.progress==REACH[i],progress=w.progress,world=w.task,starts=w.starts)
        print(i,sp,total.sum(1).mean(),w.progress.mean(),flush=True)

def xland(g):
    # Unordered type pairs are the unit of shift. The PPO teacher predates this split.
    from icrl_bench.envs.xland import data
    rng=np.random.default_rng(2026124191)
    r=g.xl.rs('train')
    typ=np.asarray(r.rules[...,0])
    ix=np.flatnonzero((typ!=0).sum(1)==2)
    pair=np.sort(typ[ix],axis=1)[:,-2:]
    types,inv=np.unique(pair,axis=0,return_inverse=True)
    unseen=rng.permutation(len(types))[:14]
    future=np.isin(inv.ravel(),unseen)
    fit=rng.permutation(ix[~future])
    test=rng.permutation(ix[future])
    ix3=np.arange(128)
    r3=g.xl.rs('OOD')
    for b,(sp,ids) in enumerate([('train',fit[:1024]),('ID',fit[1024:1152]),('OOD',test[:128]),('Three',ix3)]):
        g.rules[sp]=jax.tree.map(lambda v:v[ids],r3 if sp=='Three' else r)
        g.sets[sp]=dict(world=ids,keys=np.asarray(jax.random.split(key(2026124191,b),(len(ids),20))))
    def pairs(sp):return set(map(tuple,np.sort(np.asarray(g.rules[sp].rules[...,0]),1)[:,-2:]))
    assert pairs('ID')<=pairs('train') and not pairs('OOD')&pairs('train')
    g.n=128

def make(i,s):
    if i in REACH:return Ordered(i,s)
    if i==194:return Nav(s)
    g=Game({178:80,179:80,189:81,190:88,191:82,192:85,193:89}[i],s)
    if i==179:g.reveal_corners=True
    if i==189:
        ref=g.sets['ID']
        altered=ref['world'].copy()
        altered[:,2]=g.sets['OOD']['world'][:,2]
        g.sets['Gain']=dict(ref,world=altered)
        g.sets['Start']=dict(ref,starts=ref['starts']*2.5)
        g.sets['OOD']=dict(ref,world=altered)
    if i==190:
        g.sets['OOD'].update({k:g.sets['ID'][k] for k in ('slip','starts')})
        g.sets['Map']=g.sets['OOD']
        g.sets['Slip']=g.sets['ID']
    if i==191:xland(g)
    g.ntrain=len(g.sets['train']['world'])
    assert g.n==TASK[i][1] and g.ntrain>=TASK[i][4]
    return g

class Nav:
    e,n,k,h,a,d,ntrain=194,20,40,20,21,2,80
    def __init__(self,s):
        self.s=s
        theta=np.linspace(0,np.pi,100)
        np.random.RandomState(0).shuffle(theta)
        u=np.stack((np.cos(theta),np.sin(theta)),1).astype('f')
        self.sets={'train':dict(world=.7*u[:80]),'ID':dict(world=.7*u[80:]),'OOD':dict(world=u[80:])}
    def target(self):return self.sets['train']['world']
    def make_roll(self,ag,train,random=False):
        theta=np.linspace(0,2*np.pi,20,endpoint=False)
        vec=j.asarray(np.vstack([np.stack((np.cos(theta),np.sin(theta)),1),[0.,0.]]),'f')
        @jax.jit
        def run(par,goal,limit,seed):
            n=len(goal)
            def episode(st,i):
                def step(c,t):
                    pos,mem=c
                    q=j.concatenate([pos,j.full((n,1),i/40),j.full((n,1),t/20)],1)
                    diff=goal-pos
                    y=j.where(j.linalg.norm(diff,axis=1)<.2,20,(diff@vec.T).argmax(1))
                    rng=key(seed,i*20+t)
                    if random:a=jax.random.randint(rng,(n,),0,21)
                    else:
                        a,z=ag.act(par,mem,q,rng,i,0)
                        if train:a=j.where(limit==1,y,a)
                    nxt=(pos+.1*vec[a]).clip(-1,1)
                    r=(j.linalg.norm(nxt-goal,axis=1)<.2)
                    x=j.concatenate([q,jax.nn.one_hot(a,21),j.full((n,1),t==19),r[:,None]],1)
                    live=j.full((n,),i<limit)
                    if not random:mem=ag.update(par,mem,i,x,live,r,z)
                    if getattr(ag,'cross_tape',False):
                        assert not train
                        return (nxt,mem),(r,a,x)
                    return (nxt,mem),(x,q,y,live) if train else r
                (_,mem),result=jax.lax.scan(step,(j.zeros((n,2)),st),j.arange(20))
                return mem,result
            return jax.lax.scan(episode,() if random else ag.init(n),j.arange(40))[1]
        def collect(par,sp,ix,limit,mode,seed):
            data=run(par,self.sets[sp]['world'][ix],limit,seed)
            if train:return tuple(np.moveaxis(np.asarray(x),2,0).reshape(len(ix),800,*x.shape[3:]) for x in data)
            if getattr(ag,'cross_tape',False):
                b,a,x=[np.moveaxis(np.asarray(v),2,0) for v in data]
                r=b.sum(-1)
                return r,np.zeros_like(r),r>0,np.full_like(r,20),a,x
            r=np.asarray(data).sum(1).T
            return r,np.zeros_like(r),r>0,np.full_like(r,20)
        return collect
