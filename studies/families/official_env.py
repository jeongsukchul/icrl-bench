"""SymbolicAlchemy slot transition kernel. Public queries never contain planning state."""
import ctypes as ct
import jax
import jax.numpy as j
import numpy as np
from parity_spec import ROOT,out,write

def labels(w,states):
    # rows [batch,trial,time,15], first three entries are node ids and 8 is absent.
    b,k,h,_=states.shape
    fn=ct.CDLL(str(ROOT/'deps/teacher177.so')).labels
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5
    fn.restype=None
    arrays=[w['moves'].repeat(k,0),w['pay'].repeat(k,0),w['pots'][:,:k],states]
    arrays=[np.ascontiguousarray(a,np.int32) for a in arrays]
    assert arrays[0].shape==(b*k,8,6) and arrays[1].shape==(b*k,8)
    assert arrays[2].shape==(b,k,12) and (states[:,:,:,:3]<9).all()
    ans=np.zeros((b,k,h),np.int32)
    fn(b*k,h,*[a.ctypes.data for a in arrays],ans.ctypes.data)
    return ans%64,ans//64

def mask(q):
    stone=q[:,4:15:5]==0
    potion=q[:,16:39:2]==0
    choices=stone[:,:,None]&j.pad(potion,((0,0),(1,0)),constant_values=True)[:,None]
    return j.pad(choices.reshape(len(q),39),((0,0),(1,0)),constant_values=True)

def start(w,k):
    x=w['stones'][:,k]
    return j.concatenate((x,j.ones((len(x),12),j.int32)),1)

def query(w,x,k,t):
    b=len(x)
    stone=w['obs'][j.arange(b)[:,None],x[:,:3]].reshape(b,15)
    used=1-x[:,3:]
    potion=j.stack([j.where(used,1.,w['pots'][:,k]/3.-1.),used],-1)
    return j.concatenate((stone,potion.reshape(b,24),j.full((b,1),k/10),j.full((b,1),t/20)),1)

def step(w,x,k,a):
    row=j.arange(len(x))
    i=(a-1).clip(0)//13
    p=(a-1).clip(0)%13-1
    slot=p.clip(0)
    node=x[row,i]
    move=(a>0)&(node<8)
    dose=move&(p>=0)&(x[row,3+slot]>0)
    give=move&(p<0)
    nxt=w['moves'][row,node.clip(0,7),w['pots'][row,k,slot]]
    r=j.where(give,w['pay'][row,node.clip(0,7)],0)
    x=x.at[row,i].set(j.where(give,8,j.where(dose,nxt,node)))
    return x.at[row,3+slot].set(j.where(dose,0,x[row,3+slot])),r

class Alchemy:
    e=177
    k,h,n,ntrain,d,a=10,20,128,256,69,40
    def __init__(self,seed):
        self.s=seed
        self.sets={}
        for sp in ('train','ID','OOD'):
            with np.load(out(177)/(sp+'.npz')) as f:self.sets[sp]={k:f[k] for k in f.files if k!='level'}
    def target(self):return self.sets['train']['world']
    def make_roll(self,ag,train,random=False):
        @jax.jit
        def run(par,w,limit,seed,demo):
            b=len(w['obs'])
            def trial(memory,k):
                def one(c,t):
                    x,mem=c
                    q=query(w,x,k,t)
                    key=jax.random.fold_in(jax.random.PRNGKey(seed),20*k+t)
                    if random:
                        a=jax.random.categorical(key,j.where(mask(q),0.,-1e9))
                    else:
                        a,info=ag.act(par,mem,q,key,k,0)
                        if train:a=j.where(limit==1,demo[:,t],a)
                    nxt,r=step(w,x,k,a)
                    tok=j.concatenate((q,jax.nn.one_hot(a,40),j.full((b,1),t==19),r[:,None]/15),1)
                    if not random:mem=ag.update(par,mem,k,tok,j.ones(b,bool),r==15,info)
                    if getattr(ag,'cross_tape',False):
                        assert not train
                        return (nxt,mem),(a,r,tok)
                    if getattr(ag,'noise_probe',False):
                        assert not train
                        return (nxt,mem),(a,r,info)
                    return (nxt,mem),(tok,x) if train else (a,r)
                (_,mem),data=jax.lax.scan(one,(start(w,k),memory),j.arange(20))
                return mem,data
            init=() if random else ag.init(b)
            return jax.lax.scan(trial,init,j.arange(10))[1]
        def collect(par,sp,ix,limit,mode,seed):
            w={k:v[ix] for k,v in self.sets[sp].items()}
            demo=np.zeros((len(ix),20),'i')
            if train and not random and limit==1:
                demo=np.load(out(177)/'demo.npy')[ix]
            a,b,*extra=(np.asarray(x).transpose(2,0,1,*range(3,x.ndim)) for x in run(par,w,j.int32(limit),seed,demo))
            if train:
                t=a[:,:limit].reshape(len(ix),limit*20,-1)
                y,_=labels(w,b[:,:limit])
                y=y.reshape(len(ix),-1)
                assert np.asarray(mask(j.asarray(t[:,:,:41].reshape(-1,41))))[np.arange(y.size),y.flatten()].all()
                return t,t[:,:,:41],y,np.ones_like(y,bool)
            self.extra=dict(action=a,step_reward=b,submissions=((a%13)==1).sum(2),potions=((a>0)&(a%13!=1)).sum(2))
            payload=b.sum(2),np.zeros((len(ix),10)),(b==15).any(2),np.full((len(ix),10),20)
            if getattr(ag,'cross_tape',False):return (*payload,a,extra[0])
            return (*payload,extra[0].sum(2)) if extra else payload
        return collect

def test():
    from official_bank import native
    game=Alchemy(42)
    checked=0
    for sp,w in game.sets.items():
        level=str(np.load(out(177)/(sp+'.npz'))['level'])
        # Replay all 40 commands, including spent and empty slots, over complete native episodes.
        for idx in range(3):
            env=native(level,w['source'][idx])
            ts=env.reset()
            world={key:j.asarray(v[idx:idx+1]) for key,v in w.items()}
            actions=np.random.default_rng(100+idx).permutation(np.tile(np.arange(40),5))
            @jax.jit
            def trace(a):
                def trial(k):
                    def body(x,t):
                        q=query(world,x,k,t)
                        nxt,r=step(world,x,k,a[k*20+t,None])
                        return nxt,(q[0,:39],r[0])
                    return jax.lax.scan(body,start(world,k),j.arange(20))[1]
                return jax.vmap(trial)(j.arange(10))
            q,r=map(np.asarray,trace(j.asarray(actions)))
            for h,a in enumerate(actions):
                k,t=divmod(h,20)
                np.testing.assert_allclose(q[k,t],ts.observation['symbolic_obs'],atol=1e-6)
                ts=env.step(int(a))
                assert ts.reward==r[k,t] and ts.last()==(h==199)
                checked+=1
    w=game.sets['train']
    # Expert on the first trial. Replan from the current state with a decreasing time limit.
    x=start(w,0)
    returns=np.zeros(len(x))
    demo=[]
    advance=jax.jit(step)
    for t in range(20):
        states=np.broadcast_to(np.asarray(x)[:,None,None,:],(len(x),1,t+1,15))
        a,v=labels(w,states)
        if t==0:opt=v[:,0,0]
        np.testing.assert_equal(returns+v[:,0,t],opt)
        action=a[:,0,t]
        demo.append(action)
        x,r=advance(w,x,0,action)
        returns+=np.asarray(r)
    np.testing.assert_equal(returns,opt)
    np.save(out(177)/'demo.npy',np.stack(demo,1))
    for i in range(5):
        env=native('rotation_and_random_bottleneck',w['source'][i])
        env.reset()
        assert sum(env.step(int(a[i])).reward for a in demo)==returns[i]
    write(out(177)/'tested',native_steps=checked,optimal_first=float(returns.mean()),worlds=len(returns))
    print('Verified',checked,returns.mean())
if __name__=='__main__':test()
