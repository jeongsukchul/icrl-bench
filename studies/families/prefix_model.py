"""Query-only Transformers. All attention keys are completed public transitions."""
import jax
import jax.numpy as j
from flax import linen as nn

class Memory(nn.Module):
    @nn.compact
    def __call__(self,x):
        return nn.Dense(32)(nn.silu(nn.Dense(48)(x)))

class Read(nn.Module):
    @nn.compact
    def __call__(self,h,x,valid):
        # Shared token projections, two 8-wide key/value heads. Empty prefix returns zero.
        q=nn.Dense(16)(nn.LayerNorm()(h)).reshape(len(x),-1,2,8)
        k,v=j.split(x,2,-1)
        scores=j.einsum('bqhd,bthd->bhqt',q,k.reshape(len(x),-1,2,8))*(8**-.5)
        mask=valid[:,None,None,:]
        a=nn.softmax(j.where(mask,scores,-1.e8),axis=-1)*mask
        read=j.einsum('bhqt,bthd->bqhd',a,v.reshape(len(x),-1,2,8))
        y=h+nn.Dense(32)(read.reshape(*h.shape[:2],16))
        return y+nn.Dense(32)(nn.gelu(nn.Dense(96)(nn.LayerNorm()(y))))

class Policy(nn.Module):
    actions:int
    continuous:bool
    @nn.compact
    def __call__(self,mem,mask,q,z):
        h=nn.Dense(32)(q)[:,None]
        if z.shape[1]:
            # Query reads each sample as a separate token. Include a learned null option.
            codes=nn.Dense(32)(z)
            choices=j.concatenate((codes,h),1)
            h=h+nn.MultiHeadDotProductAttention(2)(h,choices)
        for _ in range(2):
            h=Read()(h,mem,mask)
        a=nn.Dense(self.actions)(nn.LayerNorm()(h[:,0]))
        return j.tanh(a) if self.continuous else a

class Estimator(nn.Module):
    kind:str
    d:int
    def setup(self):
        self.slots=self.param('query',nn.initializers.normal(.1),(1,4,32))
        self.read=Read()
        self.net=nn.Sequential([nn.Dense(96),nn.silu,nn.Dense(96),nn.silu,
                              nn.Dense(self.d if self.kind=='Point' else 20 if self.kind=='HT' else 2*self.d)])
        if self.kind=='FM':
            self.inp=nn.Dense(32)
            self.velocity=Read()
            self.out=nn.Dense(self.d)
        if self.kind=='HT':
            self.decode=nn.Sequential([nn.Dense(64),nn.silu,nn.Dense(1)])
    def flow(self,h,z,t):
        a=self.inp(j.concatenate((z,t),-1))
        return self.out(self.velocity(a,h,j.ones(h.shape[:2],bool)))
    def __call__(self,mem,mask,key,count=1,target=None,noise=None,x=None):
        n=len(mem)
        h=self.read(j.broadcast_to(self.slots,(n,4,32)),mem,mask)
        if self.kind=='FM':
            if target is not None:
                k,r=jax.random.split(key)
                t=jax.random.uniform(k,(n,1,1))
                eps=jax.random.normal(r,(n,1,self.d))
                v=target[:,None]-eps
                return j.square(self.flow(h,eps+t*v,t)-v).mean()
            def update(i,z):
                return z+self.flow(h,z,j.full((*z.shape[:2],1),i/16.))/16
            return jax.lax.fori_loop(0,16,update,noise)
        pred=self.net(h.reshape(n,-1))
        if self.kind=='Point':
            return pred[:,None] if target is None else j.square(pred-target).mean()
        mu,ls=j.split(pred,2,-1)
        ls=j.clip(ls,-4,1)
        if self.kind=='HT':
            if target is None:return j.concatenate((mu,j.exp(ls)),1)[:,None]
            z=mu+j.exp(ls)*jax.random.normal(key,mu.shape)
            z=j.broadcast_to(z[:,None],(*mask.shape,10))
            y=self.decode(j.concatenate((x[:,:,:-1],z),-1))[...,0]
            return (j.square(y-x[:,:,-1])*mask).sum()/j.maximum(mask.sum(),1)+.0005*(mu**2+j.exp(2*ls)-1-2*ls).mean()
        if target is None:return mu[:,None]+j.exp(ls[:,None])*noise
        return (ls+.5*j.square((mu-target)*j.exp(-ls))).mean()

def encode(p,x):
    return Memory().apply(p,x)

def append(memory,token,active):
    mem,n=memory
    slots=n%mem.shape[1]
    ids=j.arange(len(mem))
    new=mem.at[ids,slots].set(j.where(active[:,None],token,mem[ids,slots]))
    return new,n+active.astype(j.int32)

def draw(est,p,mem,mask,key,count,noise):
    if est is None:return j.zeros((len(mem),0,1))
    return est.apply(p,mem,mask,key,count,noise=noise)

def memory(n,l):
    return j.zeros((n,l,32)),j.zeros(n,j.int32)

class Agent:
    """State contains only completed public keys, masks, and the first successful sample."""
    def __init__(self,kind,zdim,actions,continuous,length):
        self.kind=kind.rstrip('18')
        self.count=8 if kind.endswith('8') else 1
        self.d=zdim
        self.length=length
        self.policy=Policy(actions,continuous)
        self.est=None if kind in ('DPT','ASTEROID') else Estimator(self.kind,zdim)

    def init(self,n):
        shape=(n,self.count,self.d)
        return (j.zeros((n,self.length,64 if self.est else 32)),j.zeros(n,j.int32),
                j.full(n,-1,j.int32),j.zeros(shape),j.zeros(shape))

    def act(self,p,st,q,rng,ep,mode):
        mem,number,first,saved_eps,saved_z=st
        mask=j.arange(self.length)[None]<number[:,None]
        key,ak=jax.random.split(rng)
        eps=jax.random.normal(key,saved_eps.shape)
        use=((first>=0)&(first<ep))[:,None,None]
        eps=j.where(use&(mode==1),saved_eps,eps)
        z=draw(self.est,p.get('est'),mem[:,:,32:],mask,key,self.count,eps)
        if self.kind in ('FM','Gaussian'):
            z=j.where(use&(mode==2),saved_z,z)
        logits=self.policy.apply(p['policy'],mem[:,:,:32],mask,q,z)
        a=logits if self.policy.continuous else jax.random.categorical(ak,logits)
        return a,(eps,z)

    def update(self,p,st,ep,x,valid,success,proposal):
        mem,n,first,se,sz=st
        v=encode(p['polmem'],x)
        if self.est:
            v=j.concatenate((v,encode(p['estmem'],x)),axis=-1)
        mem,n=append((mem,n),v,valid)
        if self.kind in ('FM','Gaussian'):
            mark=valid&success&(first<0)
            first=j.where(mark,ep,first)
            se,sz=[j.where(mark[:,None,None],a,b) for a,b in zip(proposal,(se,sz))]
        return mem,n,first,se,sz
