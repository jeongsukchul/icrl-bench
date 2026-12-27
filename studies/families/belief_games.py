"""Online decision tasks with enumerable posterior. Train on prefixes only."""
import numpy as np
import jax
import jax.numpy as j
from common import ROOT
from belief_specs import SPECS,es

MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
def norm(x,d): return x*(2./(d-1))-1

class Room:
    def __init__(self,e,s):
        self.e,self.s=e,s
        name,self.n,self.k,self.h,*_=SPECS[e]
        self.d=d=int(name[4:])
        self.grid=np.indices((d,d),dtype=np.int32).reshape(2,-1).T
        np.random.RandomState(0).shuffle(self.grid)
        self.goals=self.grid[-self.n:]
    def train(self):
        rng=np.random.default_rng([self.s,55])
        d,L=self.d,self.h
        n=80000
        goals=np.tile(self.grid[:-self.n],(int(np.ceil(n/(d*d-self.n))),1))[:n].copy()
        rng.shuffle(goals)
        actions=rng.integers(0,5,(n,L),dtype=np.uint8)
        # Store integer coordinates and actions. No buffer of float trajectory embeddings.
        path=np.zeros((n,L+1,2),np.uint8)
        for i in range(L):
            path[:,i+1]=np.clip(path[:,i]+MOVES[actions[:,i]],0,d-1)
        X,A,G=map(j.asarray,(path,actions,goals))
        def held(key,test):
            a,b,c,t=jax.random.split(key,4)
            length=jax.random.randint(b,(64,1),0,L+1)
            indices=j.arange(L)[None]+length-L
            mask=indices>=0
            bank=j.asarray(self.goals if test else self.grid[:-self.n])
            goal=bank[jax.random.randint(a,(64,),0,len(bank))]
            moves=jax.random.randint(t,(L,64),0,5)
            def step(pos,action):
                nxt=(pos+j.asarray(MOVES)[action]).clip(0,d-1)
                return nxt,self.transition(pos,action,nxt,(nxt==goal).all(-1))
            hist=jax.lax.scan(step,j.zeros((64,2),j.int32),moves)[1]
            q=jax.random.randint(c,(64,2),0,d)
            dx,dy=(goal-q).T
            target=j.where(dy!=0,j.where(dy>0,2,3),j.where(dx!=0,(dx<0).astype(j.int32),4))
            return hist[indices.clip(0),j.arange(64)[:,None]]*mask[...,None],mask,norm(q,d),norm(goal,d),target
        self.validation={'seen':lambda r:held(r,False),'unseen':lambda r:held(r,True)}
        def batch(key):
            a,b,c=jax.random.split(key,3)
            rows=jax.random.randint(a,(64,),0,n)
            length=jax.random.randint(b,(64,1),0,L+1)
            indices=j.arange(L)[None]+length-L
            mask=indices>=0
            i=rows[:,None]
            pre=X[i,indices.clip(0)].astype(j.int32)
            post=X[i,indices.clip(0)+1].astype(j.int32)
            r=(post==G[rows,None]).all(-1)
            x=self.transition(pre,A[i,indices.clip(0)],post,r)
            q=jax.random.randint(c,(64,2),0,d)
            dx,dy=(G[rows]-q).T
            label=j.where(dy!=0,j.where(dy>0,2,3),j.where(dx!=0,(dx<0).astype(j.int32),4))
            return x*mask[...,None],mask,norm(q,d),norm(G[rows],d),label
        return batch
    def transition(self,pre,a,post,r):
        return j.concatenate([norm(pre,self.d),jax.nn.one_hot(a,5),norm(post,self.d),r[...,None]],-1)
    def exact(self,x,mask,key):
        d=self.d
        xy=j.rint((x[...,7:9]+1)*(d-1)/2).astype(j.int32)
        cells=xy[...,0]*d+xy[...,1]
        hit=mask&(x[...,-1]>0)
        used=j.zeros((len(x),d*d),j.int32).at[j.arange(len(x))[:,None],cells].max(mask.astype(j.int32))
        # Uniform ranks avoid materializing 8 independent matrices of random logits.
        cum=j.cumsum(1-used,1)
        rank=jax.random.uniform(key,(len(x),8))*cum[:,-1:]
        pick=jax.vmap(lambda c,r:j.searchsorted(c,r,side='right'))(cum,rank)
        pick=j.where(hit.any(1,keepdims=True),j.max(j.where(hit,cells,0),1,keepdims=True),pick)
        return norm(j.stack([pick//d,pick%d],-1),d)
    def evaluate(self,act,save):
        n,k,h,d=self.n,self.k,self.h,self.d
        def episode(params,mem,goal,start,key):
            def step(st,rand):
                hist,mask,pos=st
                a=act(params,hist,mask,norm(pos,d),rand)
                post=(pos+j.asarray(MOVES)[a]).clip(0,d-1)
                r=(post==goal).all(-1)
                tok=self.transition(pos,a,post,r)
                return (*append(hist,mask,tok),post),(post,r,a)
            out,(post,r,a)=jax.lax.scan(step,(*mem,start),jax.random.split(key,h))
            return out[:2],(post,r,a)
        run=jax.jit(episode)
        for i,sp in enumerate(('ID','OOD')):
            rng=np.random.default_rng([es(self.e),i])
            starts=rng.integers(d,size=(n,k,2),dtype=np.int32)*i
            history=(j.zeros((n,h,10)),j.zeros((n,h),bool))
            rows=[]
            for ep in range(k):
                history,trace=run(act.params,history,j.asarray(self.goals),j.asarray(starts[:,ep]),
                                  jax.random.fold_in(jax.random.PRNGKey(es(self.e)),ep))
                rows.append(jax.tree.map(np.asarray,trace))
            pos,r,a=[np.stack(z,axis=1).swapaxes(0,2) for z in zip(*rows)]
            prev=np.concatenate([starts[:,:,None],pos[:,:,:-1]],2)
            np.testing.assert_array_equal((prev+MOVES[a]).clip(0,d-1),pos)
            np.testing.assert_array_equal((pos==self.goals[:,None,None]).all(-1),r)
            visit=np.array([[len(np.unique(z[:,0]*d+z[:,1])) for z in row] for row in pos])
            found=r.any(2)
            save(sp,reward=r.sum(2),success=found,first_step=np.where(found,r.argmax(2)+1,h+1),
                 coverage=visit,world=self.goals,starts=starts,actions=a.astype(np.int8))
def append(hist,mask,token):
    return (j.concatenate([hist[:,1:],token[:,None]],1),
            j.concatenate([mask[:,1:],j.ones((len(mask),1),bool)],1))

def teacher_path(seed):
    return ROOT.parent/'alchemy_e11_1217'/'out'/str(seed)/'teacher.npz'


def full_teacher_codes(seed, reward):
    """E11 Full was standardized over rule/axis pairs. The axis only selects a logit head."""
    with np.load(teacher_path(seed)) as data:
        z = data['z'][0]
        logits = data['logits'][0]
    np.testing.assert_array_equal(logits.argmax(-1), np.asarray(reward).argmax(-1).ravel())
    assert z.shape == (48, 3, 32) and np.isfinite(z).all()
    codes = z[:, 0]
    np.testing.assert_allclose(z, np.broadcast_to(codes[:, None], z.shape), atol=1e-6)
    np.testing.assert_allclose(codes.mean(0), 0., atol=1e-5)
    np.testing.assert_allclose(codes.std(0), 1., atol=1e-5)
    assert len(np.unique(codes, axis=0)) == 48
    return codes


class Alchemy:
    def __init__(self,e,s):
        self.e,self.s=e,s
        with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as f:
            self.rules,self.reward,self.outcome=[j.asarray(f[x],j.float32) for x in ('physics','r','t')]
        if e == 'E62':
            # Both supervised targets and Exact8 draws use the same frozen lookup.
            # Public transitions and expert action labels still come from the original simulator.
            self.rules = j.asarray(full_teacher_codes(s, self.reward), j.float32)
    def transition(self,axis,a,y):
        r=self.reward[y,axis,a]
        return j.concatenate([jax.nn.one_hot(axis,3),jax.nn.one_hot(a,6),
                              jax.nn.one_hot(self.outcome[y,axis,a],8),r[...,None]/15],-1)
    def train(self):
        rng=np.random.default_rng([self.s,58])
        n=8192
        y=j.asarray(rng.integers(48,size=n))
        axis=j.asarray(rng.integers(3,size=(n,10)))
        a=j.asarray(rng.integers(6,size=(n,10)))
        history=self.transition(axis,a,y[:,None])
        def batch(key):
            i,t=jax.random.split(key)
            rows=jax.random.randint(i,(64,),0,n)
            step=jax.random.randint(t,(64,),0,10)
            idx=j.arange(10)[None]+step[:,None]-10
            mask=idx>=0
            q=axis[rows,step]
            return (history[rows[:,None],idx.clip(0)]*mask[...,None],mask,
                    jax.nn.one_hot(q,3),self.rules[y[rows]],self.reward[y[rows],q].argmax(-1))
        return batch
    def exact(self,x,mask,key):
        i=x[...,:3].argmax(-1)
        a=x[...,3:9].argmax(-1)
        match=(self.outcome[:,i,a]==x[...,9:17].argmax(-1))|~mask
        valid=match.all(-1).T
        return self.rules[jax.random.categorical(key,j.where(valid,0.,-j.inf),shape=(8,len(x))).T]
    def evaluate(self,act,save):
        rng=np.random.default_rng(es(self.e))
        seq=np.stack([np.r_[np.concatenate([rng.permutation(3) for _ in range(3)]),rng.integers(3)] for _ in range(32)])
        grouped=np.stack([np.concatenate([row[row==x] for x in rng.permutation(3)]) for row in seq])
        n=1536
        y=j.tile(j.arange(48),32)
        @jax.jit
        def simulate(params,order):
            def step(mem,pair):
                axis,key=pair
                a=act(params,*mem,jax.nn.one_hot(axis,3),key)
                r=self.reward[y,axis,a]
                return append(*mem,self.transition(axis,a,y)),(r,a)
            return jax.lax.scan(step,(j.zeros((n,10,18)),j.zeros((n,10),bool)),
                (order.T,jax.random.split(jax.random.PRNGKey(es(self.e)),10)))[1]
        for sp,order in zip(('ID','OOD'),(seq,grouped)):
            order=np.repeat(order,48,0)
            r,a=simulate(act.params,j.asarray(order))
            save(sp,reward=np.asarray(r.T),success=np.asarray(r.T==15),world=np.asarray(y),
                 order=order,actions=np.asarray(a.T))
