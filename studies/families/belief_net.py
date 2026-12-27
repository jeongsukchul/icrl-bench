"""Transition-conditioned reward VAE and context estimators. No hidden inputs at test."""
import jax
import jax.numpy as j
from flax import linen as nn
import optax

class Encoder(nn.Module):
    @nn.compact
    def __call__(self,x,mask):
        v=nn.silu(nn.Dense(64)(x))
        v=nn.Dense(64)(v)
        score=nn.Dense(4)(nn.tanh(v))
        att=nn.softmax(j.where(mask[...,None],score,-1e8),axis=1)*mask[...,None]
        pool=j.einsum('btn,btd->bnd',att,v).reshape(len(x),-1)
        return nn.silu(nn.Dense(96)(j.concatenate([pool,mask.mean(1,keepdims=True)],-1)))

class Model(nn.Module):
    kind:str
    d:int
    def setup(self):
        self.enc=Encoder()
        dim=20 if self.kind=='VAE' else self.d*(2 if self.kind=='Gaussian' else 1)
        self.head=nn.Sequential([nn.Dense(128),nn.silu,nn.Dense(128),nn.silu,nn.Dense(dim)])
        if self.kind=='VAE':
            self.decoder=nn.Sequential([nn.Dense(64),nn.silu,nn.Dense(32),nn.silu,nn.Dense(1)])
    def __call__(self,x,mask,y,key):
        h=self.enc(x,mask)
        if self.kind=='FM':
            a,b=jax.random.split(key)
            eps=jax.random.normal(a,y.shape)
            t=jax.random.uniform(b,(len(y),1))
            v=self.head(j.concatenate([h,(1-t)*eps+t*y,t],-1))
            return j.square(v-(y-eps)).mean()
        pred=self.head(h)
        if self.kind=='PointFit':
            return j.square(pred-y).mean()
        mu,ls=j.split(pred,2,-1)
        ls=j.clip(ls,-4.,1.)
        if self.kind=='Gaussian':
            return (ls+.5*j.square((mu-y)*j.exp(-ls))).mean()
        z=mu+j.exp(ls)*jax.random.normal(key,mu.shape)
        decoder_in=j.concatenate([x[:,:,:-1],j.broadcast_to(z[:,None],(*x.shape[:2],10))],-1)
        r=self.decoder(decoder_in)[...,0]
        kl=.5*(j.square(mu)+j.exp(2*ls)-1-2*ls).mean()
        return (j.square(r-x[:,:,-1])*mask).sum()/j.maximum(1,mask.sum())+.001*kl

    def draw(self,x,mask,key,n,*,noise=None):
        h=self.enc(x,mask)
        eps = jax.random.normal(key,(n,len(x),self.d)).swapaxes(0,1) if noise is None else noise
        assert eps.shape == (len(x),n,self.d)
        if self.kind=='FM':
            cond=j.repeat(h[:,None],n,axis=1)
            def advance(i,y):
                t=j.full((*y.shape[:-1],1),i/16.)
                return y+self.head(j.concatenate([cond,y,t],-1))/16.
            return jax.lax.fori_loop(0,16,advance,eps)
        pred=self.head(h)
        if self.kind=='PointFit':return pred[:,None]
        mu,ls=j.split(pred,2,-1)
        sd=j.exp(j.clip(ls,-4.,1.))
        if self.kind=='VAE':return j.concatenate([mu,sd],-1)[:,None]
        return mu[:,None]+sd[:,None]*eps

class Student(nn.Module):
    actions:int
    continuous:bool
    @nn.compact
    def __call__(self,x,mask,q,z):
        # Right-aligned public transition tokens, followed by parallel belief slots and query.
        h=nn.Dense(32,name='transition')(x)
        h=h+self.param('pos',nn.initializers.normal(.02),(1,x.shape[1],32))
        query=nn.Dense(32,name='query')(q)[:,None]
        tok=nn.Dense(32,name='belief')(z)
        h=j.concatenate([h,tok,query],1)
        valid=j.pad(mask,((0,0),(0,z.shape[1]+1)),constant_values=True)
        causal=j.tril(j.ones((h.shape[1],h.shape[1]),bool))
        # All belief slots can see their prefix and themselves. No arbitrary ordering of samples.
        idx=j.arange(h.shape[1])
        blocked=(idx[:,None]<len(idx)-1)&(idx[None,:]>=x.shape[1])&(idx[:,None]!=idx[None,:])
        allow=(causal&~blocked)[None,None]&valid[:,None,None,:]
        for _ in range(4):
            v=nn.LayerNorm()(h)
            v=nn.SelfAttention(num_heads=2,dropout_rate=0.)(v,mask=allow)
            h=h+v
            h=h+nn.Dense(32)(nn.gelu(nn.Dense(128)(nn.LayerNorm()(h))))
        out=nn.Dense(self.actions)(nn.LayerNorm()(h[:,-1]))
        return j.tanh(out) if self.continuous else out

def policy_loss(output,label,continuous):
    if continuous:return j.square(output-label).mean()
    return optax.softmax_cross_entropy_with_integer_labels(output,label).mean()
