"""Run the E41 two-region estimator study for one training seed."""
import sys
from functools import partial
import numpy as np
import jax
import jax.numpy as j
import optax
from flax import linen as nn, serialization
from common import ROOT, note, write
from e40 import RewardVAE, Policy, fit
from e40_data import features, posterior, counts
from e41_data import (NEW, ES, POOL, DRAWS, SEEDS, CODE, CODES, METHODS, EST,
                      variants, benchmarks, replay)
from e41_models import Estimator, estimator_loss, sampler, policy_fit


def make_estimator(kind,dim,keys):
    net = Estimator(dim,kind)
    init = net.init(keys[0],j.zeros((1,8,23)),j.zeros((1,dim)),j.zeros((1,1)))
    @jax.jit
    def train(data,y,idx,aux):
        center = y.mean(0)
        def loss(p,x,target,key):
            return estimator_loss(net,p,x,target,key,aux,center)
        return fit(init,loss,(data,y),idx,jax.random.split(keys[2],1000))
    return train,sampler(net)


def draw_goal(p,u):
    return np.minimum((p.cumsum(-1)[:,None,:] < u[:,:,None]).sum(-1),15)


def pad(a):
    return np.pad(a,[(0,0)]*(a.ndim-1)+[(0,16-a.shape[-1])])


def run(seed):
    assert jax.default_backend()=='gpu' and seed in SEEDS
    path = ROOT/f'raw/E41-{seed}.npz'
    folder = ROOT/f'models/E41/s{seed}'
    assert not path.exists()
    folder.mkdir(exist_ok=False)
    def save(name,p):
        (folder/(name+'.msgpack')).write_bytes(serialization.to_bytes(p))
    old = ROOT/f'models/E40/s{seed}'
    def load(name):
        return serialization.msgpack_restore((old/(name+'.msgpack')).read_bytes())
    test,rule = benchmarks()
    x,r,hit,label,goal = replay(seed)
    neg = ~hit.any(1)
    n = int(neg.sum())
    rows = np.vstack([x[neg],*test])
    rules = np.r_[r[neg],rule,rule]
    data = features(rows,rules,np.zeros_like(rows))
    post = posterior(rows,rules)
    keys = jax.random.split(jax.random.PRNGKey(seed),6)
    init = Policy().init(keys[3],j.asarray(data[:1]),j.zeros((1,16)))
    idx = jax.random.randint(keys[4],(600,128),0,n)
    pre_idx = jax.random.randint(keys[1],(1000,128),0,n)
    bc = policy_fit(j.asarray(data[:n]),j.asarray(label[neg],dtype='f'),init,idx,jax.random.split(keys[5],600))
    out = dict(seed=seed,test=test,rule=rule,eval_seed=NEW,goal=goal)
    rng = np.random.default_rng(seed+NEW)
    size = len(rows)
    noise = rng.normal(size=(size,DRAWS,16)).astype('f')
    u = rng.random((size,DRAWS)).astype('f')
    moment = rng.normal(size=(size,DRAWS,POOL)).astype('f')
    old_data = np.load(ROOT/f'raw/E40-{seed}.npz')
    right = post[:,8:].sum(1)
    left_count = (counts(rows)==0).reshape(-1,2,8).sum(-1)
    out['Clock'] = np.zeros((2,len(rule),1),bool)
    out['Count'] = (left_count[n:,1]>left_count[n:,0]).reshape(2,-1,1)
    out['Exact'] = (right[n:]>.5).reshape(2,-1,1)

    @jax.jit
    def evaluate(p,b):
        return jax.vmap(lambda t: Policy().apply(p,j.asarray(data[n:]),t),in_axes=1,out_axes=1)(b)

    def policy(name,token,reuse=None):
        if token.ndim==2:
            token = token[:,None]
        if reuse:
            params = load(reuse)
        else:
            batch = np.broadcast_to(token[:n,:POOL],(n,POOL,16))
            params,curve = bc(j.asarray(batch))
            out[name+'_loss'] = np.asarray(curve)
            save(name,params)
        b = token[n:]
        for field,t in ((name,b),(name+'_flip',b.reshape(-1,2,*b.shape[1:])[:,::-1].reshape(b.shape))):
            logits = np.asarray(evaluate(params,j.asarray(t)))
            assert np.isfinite(logits).all()
            out[field] = (logits>0).reshape(2,len(rule),-1)
        if reuse:
            assert np.array_equal(out[name][:,:768,0],old_data[name]>0),name
        note('policy',name)

    policy('History',np.zeros((size,16),'f'),'History')
    policy('Posterior',post.astype('f'),'Posterior')
    vae = RewardVAE()
    zero = j.zeros((size,8))
    def encode(p):
        return np.asarray(vae.apply(p,j.asarray(data),zero)[1])
    v = encode(load('vae'))
    policy('VAE',v,'VAE')
    perm = np.r_[old_data['shuffle'],np.concatenate([768+128*i+np.random.default_rng(NEW+10+i).permutation(128) for i in range(3)])]
    shuffled = v.copy()
    shuffled[n:] = v[n:].reshape(2,-1,16)[:,perm].reshape(-1,16)
    policy('Swap',shuffled,'VAE')
    policy('Memory',counts(rows).astype('f'))
    policy('PosteriorDraw',np.eye(16,dtype='f')[draw_goal(post,u)])
    aeinit = vae.init(keys[0],j.asarray(data[:1]),j.zeros((1,8)))
    policy('Random',encode(aeinit))
    def ae_loss(p,b,key):
        loss,token = vae.apply(p,b,j.zeros((len(b),8)))
        mu,lv = j.split(token,2,1)
        return loss-.005*(mu**2+j.exp(lv)-lv-1).sum(1).mean()
    fitted,curve = fit(aeinit,ae_loss,(j.asarray(features(x,r,hit)),),
                       jax.random.randint(keys[1],(1000,128),0,len(x)),jax.random.split(keys[2],1000))
    save('ae',fitted)
    out['RewardAE_pre'] = np.asarray(curve)
    policy('RewardAE',encode(fitted))
    mlp = nn.Sequential([nn.Dense(64),nn.gelu,nn.Dense(64),nn.gelu,nn.Dense(8)])
    flat = j.asarray(data.reshape(size,-1))
    def regression(p,b,y,key):
        return ((mlp.apply(p,b)-y)**2).mean()
    trained,curve = fit(mlp.init(keys[0],flat[:1]),regression,(flat[:n],j.asarray(CODE[goal[neg]])),
                        pre_idx,jax.random.split(keys[2],1000))
    out['ZMLP_pre'] = np.asarray(curve)
    save('MLP',trained)
    policy('ZMLP',pad(np.asarray(mlp.apply(trained,flat))))
    for prefix,code in CODES.items():
        dim = code.shape[1]
        y = j.asarray(code[goal[neg]])
        models = {}
        for arm in EST:
            if arm=='Categorical' and prefix!='Raw':
                continue
            kind = arm if arm in EST[:6] else ('Gaussian' if arm.startswith('G') else 'FM')
            name = prefix+arm
            if kind not in models:
                models[kind] = make_estimator(kind,dim,keys)
            train,sample = models[kind]
            aux = {'Align':1,'NCE':2,'Obs':3,'Both':3}.get(arm[1:],0)
            inp = np.concatenate([data,np.full((size,8,1),float(arm[1:] in ('Mem','Both')),'f')],axis=-1)
            params,curve = train(j.asarray(inp[:n]),y,pre_idx,j.asarray(aux))
            out[name+'_pre'] = np.asarray(curve)
            save(name+'_est',params)
            draws = []
            for start in range(0,size,512):
                sl = np.minimum(np.arange(start,start+512),size-1)
                draws.append(np.asarray(sample(params,inp[sl],noise[sl,:,:dim],u[sl])))
            draws = np.concatenate(draws)[:size]
            assert np.isfinite(draws).all()
            # All codes in one family have the same norm. Dot-product nearest code.
            sim = draws@code.T
            out[name+'_cells'] = sim[n:].argmax(-1).reshape(2,len(rule),DRAWS).astype('uint8')
            for mode in variants(arm):
                if mode=='Mean':
                    b = draws[:,:POOL].mean(1)
                elif mode=='Moment':
                    ref = draws[:,:POOL]
                    avg = ref.mean(1,keepdims=True)
                    b = avg + moment@(ref-avg)/np.sqrt(POOL-1).astype('f')
                elif mode=='Projected':
                    b = code[sim.argmax(-1)]
                elif mode=='Compatible':
                    b = code[np.where(post[:,None,:]>0,sim,-np.inf).argmax(-1)]
                elif arm=='Point':
                    b = draws[:,0]
                else:
                    b = draws
                policy(name+mode,pad(b))
    assert all(np.isfinite(v).all() for v in out.values()) and set(METHODS)<=set(out)
    write(path,**out)
    note('E41 finished',seed)


if __name__=='__main__':
    run(int(sys.argv[1]))
