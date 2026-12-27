"""Shared history controls and a fixed-action-network latent intervention."""
import sys,time
import jax
import jax.numpy as j
from matched_spec import *
from parity_run import Matched,train,load_model
from prefix_model import append,encode
from cross_recheck import bank

class Intervention(Matched):
    def __init__(self,g,variant):
        self.variant=variant
        super().__init__(g,variant[3:] if variant.startswith('Use') else 'FM')
    def init(self,n):
        return super().init(n),super().init(n)
    def update(self,p,st,ep,x,valid,success,proposal):
        return tuple(append(mem,encode(p[k],x),valid) for mem,k in zip(st,('polmem','othermem')))
    def act(self,p,st,q,rng,ep,mode):
        from official_env import mask as legal
        (mem,n),(other,_)=st
        valid=j.arange(self.length)[None]<n[:,None]
        r,a=jax.random.split(rng)
        arg={} if self.kind=='GMM4' else dict(noise=jax.random.normal(r,(len(q),1,self.d)))
        z=self.est.apply(p['est'],other,valid,r,**arg)
        if self.variant=='Shift':z=j.roll(z,1,axis=0)
        if self.variant=='Zero':z=j.zeros_like(z)
        if self.variant=='Drop':z=z[:,:0]
        logits=self.policy.apply(p['policy'],mem,valid,q,z)
        return jax.random.categorical(a,j.where(legal(q),logits,-1e9)),z

def alchemy(s,m,c):
    from official_env import Alchemy
    g=Alchemy(s)
    for sp in c['splits']:g.sets[sp]=bank(225,sp)
    def frozen(method):
        path=modeldir(209,s)/(method+'.msgpack')
        assert digest(path)==c['weights'][f'{s}/{method}']
        return load_model(path,training(209))
    par=frozen('FM')
    ag=Intervention(g,m)
    other=frozen(ag.kind) if ag.kind!='FM' else par
    par=dict(par,est=other['est'],othermem=other['polmem'])
    if m=='Drop':
        # Removing the latent projection changes the auto-number of the action head.
        weights=dict(par['policy']['params'])
        weights['Dense_1']=weights.pop('Dense_2')
        del weights['MultiHeadDotProductAttention_0']
        assert weights['Dense_1']['bias'].shape==(g.a,)
        par['policy']={'params':weights}
    return g,ag,par

def evaluate(i,s,m,g,ag,par,c):
    roll=g.make_roll(ag,False)
    for sp in c['splits']:
        path=raw(i,s,m,sp)
        if path.exists():continue
        tic=time.monotonic()
        batch=64 if i==227 else 128
        blocks=[]
        for u in range(0,128,batch):
            blocks.append(roll(par,sp,np.arange(u,u+batch),g.k,0,c['eval_seed']+u))
        r,cost,y,l=(np.concatenate(a) for a in zip(*blocks))
        assert r.shape==(128,g.k) and np.isfinite(r).all()
        w=g.sets[sp]
        data={a:w[a] for a in ('world','keys','starts','source','pots','stones') if a in w}
        if i==231:data.update(g.extra)
        if i in (228,229,230):data.update(progress=g.env[sp].progress)
        ref=anchor(i,s,'FM' if i==231 else 'ASTEROID',sp)
        for name in ('world','keys','starts','source','pots','stones'):
            if name in ref:np.testing.assert_array_equal(data[name],ref[name])
        if i==231 and m=='FM':
            for k,v in dict(reward=r,success=y,length=l,**data).items():np.testing.assert_array_equal(v,ref[k],err_msg=k)
        write(path,seed=s,method=m,eval_seed=c['eval_seed'],split=sp,protocol=c['protocol'],
              reward=r,success=y,length=l,seconds=time.monotonic()-tic,**data)
        print(time.strftime('%T'),path.name,flush=True)

def reuse(i,s,c):
    for m,sp in product(c['reused'],c['splits']):
        path=raw(i,s,m,sp)
        if not path.exists():
            d=anchor(i,s,m,sp)
            write(path,**dict(d,protocol=c['protocol'],reused=BASE[i]))

def run(i,s,m):
    c=guard(i)
    assert s in c['seeds'] and m in c['fresh']
    if i==231:
        if m=='FM':reuse(i,s,c)
        else:assert all(raw(i,s,'FM',sp).exists() for sp in c['splits'])
        g,ag,p=alchemy(s,m,c)
    else:
        assert jax.default_backend()=='gpu' and len(jax.devices())==1
        if m=='ASTEROID':reuse(i,s,c)
        from matched_fit import fit
        g,ag,p=fit(i,s,m,c)
    evaluate(i,s,m,g,ag,p,c)

if __name__=='__main__':
    i,s=int(sys.argv[2]),int(sys.argv[1])%100
    if sys.argv[3]=='all':
        assert i==231
        for m in guard(i)['fresh']:run(i,s,m)
    else:run(i,s,sys.argv[4])
