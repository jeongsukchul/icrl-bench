"""E40. Offline reward reconstruction, then matched public-teacher BC."""
import sys
import jax
import jax.numpy as j
import optax
from flax import linen as nn, serialization
from common import ROOT, write, note
from e40_data import ES, SEEDS, check, cases, training, posterior, features, np


class RewardVAE(nn.Module):
    @nn.compact
    def __call__(self,x,eps):
        # Reconstruct visited rewards from position, rule and a shared task code.
        h = nn.gelu(nn.Dense(64)(x.reshape(len(x),-1)))
        mu,lv = j.split(nn.Dense(16)(h),2,-1)
        lv = j.clip(lv,-8,5)
        z = mu + j.exp(.5*lv)*eps
        public = j.concatenate([x[:,:,:17],x[:,:,18:],j.repeat(z[:,None,:],8,1)],-1)
        reward = nn.Dense(1)(nn.gelu(nn.Dense(64)(public)))[...,0]
        recon = optax.sigmoid_binary_cross_entropy(reward,x[:,:,17]).sum(-1)
        kl = .5*j.sum(mu**2+j.exp(lv)-lv-1,axis=-1)
        return (recon+.01*kl).mean(),j.concatenate([mu,lv],-1)


class Policy(nn.Module):
    @nn.compact
    def __call__(self,x,b):
        h = nn.Dense(32)(x)
        h = j.concatenate([h,nn.Dense(32)(b)[:,None,:],j.zeros_like(h[:,:1])],1)
        h += self.param('pos',nn.initializers.normal(.02),(1,10,32))
        mask = nn.make_causal_mask(j.ones(h.shape[:2]))
        for _ in range(2):
            h += nn.MultiHeadDotProductAttention(2)(nn.LayerNorm()(h),mask=mask)
            h += nn.Dense(32)(nn.gelu(nn.Dense(64)(nn.LayerNorm()(h))))
        return nn.Dense(1)(nn.LayerNorm()(h[:,-1]))[:,0]


def fit(init,loss,inputs,batches,keys):
    tx = optax.adam(.001)
    def step(carry,batch):
        params,state = carry
        idx,key = batch
        value,grad = jax.value_and_grad(loss)(params,*[a[idx] for a in inputs],key)
        update,state = tx.update(grad,state,params)
        return (optax.apply_updates(params,update),state),value
    (params,_),curve = jax.lax.scan(step,(init,tx.init(init)),(batches,keys))
    return params,curve


def run(seed):
    check()
    assert seed in SEEDS and jax.default_backend()=='gpu'
    dest = ROOT/f'raw/E40-{seed}.npz'
    assert not dest.exists()
    folder = ROOT/f'models/E40/s{seed}'
    folder.mkdir(exist_ok=False)
    x,r = cases()
    tr,rule,hit,label = training(seed,x[0],r)
    neg = ~hit.any(1)
    all_x = j.asarray(features(tr,rule,hit))
    n = neg.sum()
    note('negative histories',n)
    vae,net = RewardVAE(),Policy()
    keys = jax.random.split(jax.random.PRNGKey(seed),6)
    init = vae.init(keys[0],all_x[:1],j.zeros((1,8)))
    def reconstruction(p,x,key):
        return vae.apply(p,x,jax.random.normal(key,(len(x),8)))[0]
    vp,loss = fit(init,reconstruction,(all_x,),jax.random.randint(keys[1],(1000,128),0,len(tr)),jax.random.split(keys[2],1000))
    out = dict(seed=seed,eval_seed=ES,x=x,r=r,vae_loss=np.asarray(loss),train_x=tr,train_rule=rule,hit=hit)
    (folder/'vae.msgpack').write_bytes(serialization.to_bytes(vp))
    note('VAE complete')
    rows = np.vstack([tr[neg],*x])
    rules = np.r_[rule[neg],r,r]
    data = j.asarray(features(rows,rules,np.zeros_like(rows)))
    tokens = vae.apply(vp,data,j.zeros((len(data),8)))[1]
    post = j.asarray(posterior(rows,rules),dtype=j.float32)
    netinit = net.init(keys[3],data[:1],tokens[:1])
    idx = jax.random.randint(keys[4],(600,128),0,n)
    def bc(p,x,b,y,key):
        return optax.sigmoid_binary_cross_entropy(net.apply(p,x,b),y).mean()
    @jax.jit
    def train(b):
        return fit(netinit,bc,(data[:n],b,j.asarray(label[neg],dtype=j.float32)),idx,jax.random.split(keys[5],600))
    rng = np.random.default_rng(ES+1)
    shuffle = np.concatenate([rng.permutation(256)+i*256 for i in range(3)])
    out['shuffle'] = shuffle
    for name,b in [('History',j.zeros_like(tokens)),('VAE',tokens),('Posterior',post)]:
        p,curve = train(b[:n])
        out[name+'_loss'] = np.asarray(curve)
        (folder/f'{name}.msgpack').write_bytes(serialization.to_bytes(p))
        def predict(belief):
            return np.asarray(net.apply(p,data[n:],belief)).reshape(2,-1)
        out[name] = predict(b[n:])
        if name=='VAE':
            out['Swap'] = predict(b[n:].reshape(2,-1,16)[:,shuffle].reshape(-1,16))
        note(name,'complete')
    assert all(np.isfinite(v).all() for v in out.values())
    write(dest,**out)


if __name__=='__main__':
    run(int(sys.argv[1]))
