"""Matched encoders and decision policies for E41."""
import jax
import jax.numpy as j
import optax
from flax import linen as nn
from e40 import Policy, fit
from e41_data import POOL

class Estimator(nn.Module):
    dim: int
    kind: str

    @nn.compact
    def encode(self,x):
        visits = x[:,:,:16].sum(1)
        mem = nn.Dense(32,use_bias=False)(visits) * x[:,0,-1:]
        h = nn.Dense(32)(x[:,:,:-1])
        h += self.param('pos',nn.initializers.normal(.02),(1,8,32))
        mask = nn.make_causal_mask(j.ones(h.shape[:2]))
        h += nn.MultiHeadDotProductAttention(2)(nn.LayerNorm()(h),mask=mask)
        h += nn.Dense(32)(nn.gelu(nn.Dense(64)(nn.LayerNorm()(h))))
        return nn.LayerNorm()(h+mem[:,None])

    @nn.compact
    def head(self,h,z,t):
        c = h[:,-1]
        if self.kind in ('FM','CrossFM'):
            query = j.concatenate([z,t,j.sin(j.pi*t),j.cos(j.pi*t)],-1)
            if self.kind=='CrossFM':
                q = nn.Dense(32,name='query')(query)
                c = q+nn.MultiHeadDotProductAttention(2,name='cross')(q[:,None],h)[:,0]
            c = j.concatenate([c,query],-1)
        for i in range(2):
            c = nn.gelu(nn.Dense(64,name=f'head{i}')(c))
        size = {'Gaussian':2*self.dim,'GMM4':4*(2*self.dim+1)}.get(self.kind,self.dim)
        return nn.Dense(size,name='output')(c)

    @nn.compact
    def __call__(self,x,z,t):
        h = self.encode(x)
        return self.head(h,z,t),nn.Dense(self.dim,use_bias=False)(h[:,-1]),nn.Dense(16)(h[:,-1])


def mixture(out,d):
    par = out.reshape(len(out),4,2*d+1)
    return par[:,:,:d],j.clip(par[:,:,d:2*d],-3,1),par[:,:,-1]


def unit(x):
    return x/j.sqrt((x*x).sum(1,keepdims=True)+1e-7)


def estimator_loss(net,p,x,y,key,aux,center):
    k1,k2 = jax.random.split(key)
    noise = jax.random.normal(k1,y.shape)
    t = jax.random.uniform(k2,(len(y),1))
    out,h,obs = net.apply(p,x,(1-t)*noise+t*y,t)
    if net.kind=='Point':
        base = j.mean((out-y)**2)
    elif net.kind=='Gaussian':
        mu,log = j.split(out,2,1)
        log = j.clip(log,-3,1)
        base = j.mean(log+.5*((y-mu)*j.exp(-log))**2)
    elif net.kind=='GMM4':
        mu,log,logits = mixture(out,y.shape[-1])
        lp = -(log+.5*((y[:,None]-mu)*j.exp(-log))**2).sum(-1)
        base = -jax.scipy.special.logsumexp(lp+jax.nn.log_softmax(logits),axis=-1).mean()/y.shape[-1]
    elif net.kind=='Categorical':
        base = optax.softmax_cross_entropy(out,y).mean()
    else:
        base = j.mean((out-(y-noise))**2)
    cosine = unit(h)@unit(y-center).T
    # Equal-goal examples are positives. No false negatives for repeated tasks.
    same = j.all(y[:,None]==y[None,:],axis=-1)
    nce = -.2*j.mean((jax.nn.log_softmax(cosine/.2)*same).sum(1)/same.sum(1))
    recon = j.mean((obs-x[:,:,:16].sum(1))**2)
    return base+.1*j.where(aux==3,recon,0.)+.1*j.where(aux==1,1-j.trace(cosine)/len(y),j.where(aux==2,nce,0.))


def sampler(net):
    def apply(p,h,z,t):
        return net.apply(p,h,z,t,method=net.head)
    @jax.jit
    def sample(p,x,noise,u):
        b,n,d = noise.shape
        h = net.apply(p,x,method=net.encode)
        if net.kind in ('FM','CrossFM'):
            repeated = j.repeat(h,n,0)
            def step(i,z):
                t = j.full((b*n,1),i/16.)
                return z+apply(p,repeated,z,t)/16.
            return jax.lax.fori_loop(0,16,step,noise.reshape(-1,d)).reshape(b,n,d)
        out = apply(p,h,noise[:,0],u[:,:1])
        if net.kind=='Point':
            return j.broadcast_to(out[:,None],noise.shape)
        if net.kind=='Gaussian':
            mu,log = j.split(out,2,1)
            return mu[:,None]+j.exp(j.clip(log,-3,1))[:,None]*noise
        if net.kind=='Categorical':
            cdf = j.cumsum(jax.nn.softmax(out),1)
            return jax.nn.one_hot(j.minimum((u[:,:,None]>cdf[:,None]).sum(-1),d-1),d)
        mu,log,logits = mixture(out,d)
        cdf = j.cumsum(jax.nn.softmax(logits),1)
        idx = j.minimum((u[:,:,None]>cdf[:,None]).sum(-1),3)
        row = j.arange(b)[:,None]
        return mu[row,idx]+j.exp(log[row,idx])*noise
    return sample


def policy_fit(data,label,init,idx,keys):
    model = Policy()
    # E40 uses the same data, initialization and minibatch indices.
    def loss(p,x,tokens,y,key):
        choice = jax.random.randint(key,(len(x),),0,POOL)
        token = tokens[j.arange(len(x)),choice]
        logits = model.apply(p,x,token)
        return optax.sigmoid_binary_cross_entropy(logits,y).mean()
    @jax.jit
    def train(tokens):
        return fit(init,loss,(data,tokens,label),idx,keys)
    return train
