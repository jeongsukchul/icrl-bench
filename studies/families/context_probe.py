"""Paired E124 replay. Only the two fixed public-history actors step the environment."""
import sys,hashlib,time
import numpy as np
import jax
import jax.numpy as j
from context_spec import *
from context_fit import net,teacher_code,root,Decode,OLD
from prefix_run import load_model,compact
from prefix_world import Game,key
from prefix_model import encode,Agent
from reward_transfer import route
from reward_probe import measure,target

def setup(g):
    for sid,sp in enumerate(SPLITS):
        if g.e==81:g.sets[sp]=route(ES,sp)
        else:
            w,b,k=map(np.asarray,g.dp.scenarios(ES,11+sid,g.n,sp))
            g.sets[sp]=dict(world=w,budget=b,keys=k)
    def worlds(sp):return set(map(bytes,np.asarray(g.sets[sp]['world'],np.float32)))
    assert worlds('ID').isdisjoint(worlds('OOD'))
    assert all(worlds(sp).isdisjoint(worlds('train')) for sp in SPLITS)

def collect(g,runner,source,sp):
    p=load_model(modeldir(g.e,g.s)/(source+'.msgpack'))
    data=tuple(np.asarray(a) for a in runner(p,sp,np.arange(g.n),g.k,0,ES+SPLITS.index(sp)))
    x,q,_,valid=data
    reward=np.where(valid,x[:,:,-1],0).reshape(g.n,g.k,g.h)
    ep=(reward==1).any(-1)
    goal=target(g,sp).astype('f')
    idx=np.where(ep.any(1))[0]
    t=ep.argmax(1)[idx]
    total=valid.reshape(g.n,g.k,g.h).sum(-1).cumsum(-1)
    seq=compact(data,goal,g.h)[0]
    first=(seq[idx,:,-1]==1.).argmax(1)
    right=total[idx,t]
    late=total[idx,np.minimum(t+5,g.k-1)]
    assert np.all(first<right)
    return seq[idx],dict(goal=goal[idx],index=idx,first_episode=t,
        lengths=np.stack([first,right,late],1),valid_late=(t+5<g.k),
        reward=reward.sum(2),length=valid.reshape(g.n,g.k,g.h).sum(-1),
        worlds=g.sets[sp]['world'],prefix_hash=hashlib.sha256(seq.tobytes()).hexdigest())

def fn(e,v,h):
    est=net(e,v,h)
    d=DIMS[e][v]
    @jax.jit
    def score(p,x,length,rng):
        valid=j.arange(x.shape[1])[None]<length[:,None]
        x=j.where(valid[:,:,None],x,0)
        masked=x.at[:,:,-1].set(j.where(x[:,:,-1]==1,0,x[:,:,-1]))
        noise=jax.random.normal(rng,(len(x),32,d))
        def draw(obs):
            return est.apply(p['est'],encode(p['estmem'],obs),valid,rng,32,noise=noise)
        return jax.lax.map(draw,j.stack((x,masked))).transpose(1,0,2,3)
    return score

def ref(g,truth_z):
    par=load_model(root(g,'TeacherBC'),PLAN) if g.e==81 else None
    with np.load(root(g,'Standard').with_suffix('.npz')) as meta:
        center,scale=j.asarray(meta['center']),j.asarray(meta['scale'])
    decode=Decode(g.d)
    p=load_model(root(g,'Decoder'),PLAN)
    @jax.jit
    def inv(z):return decode.apply(p,z)
    result={}
    for sp in SPLITS:
        if g.e==81:
            w=g.sets[sp]['world']
            c=np.c_[np.eye(3)[w[:,0].astype(int)],w[:,1]]
            original=teacher_code(g,par,j.asarray(c,j.float32))
        else:
            original=j.asarray(truth_z[sp])
        z=(original-center)/scale
        result[sp]=np.asarray(inv(z))
    return inv,result

def stats(e,v,z,y,worlds,inv):
    columns=['mae','masked','mask_delta','crps','masked_crps','sd','mu_mae','coverage90']
    q=z if v!='Teacher' else np.asarray(inv(z))
    if e==81 and v!='Goal':
        gate=q[:,:, :,0] if v=='Scalar' else q[:,:,:,:3].argmax(-1)
        if v=='Scalar':gate=np.rint(gate/.6+1).clip(0,2)
    sl=slice(0,2) if e==80 else slice(-1,None) if v in ('Scalar','Goal') else slice(3,4)
    samples=q[:,:,:,sl]
    u=measure(samples,y)
    lower,upper=np.quantile(samples[:,0],[.05,.95],axis=1)
    cov=((y>=lower)&(y<=upper)).mean(1)
    values=[u[:,0,0],u[:,1,0],u[:,1,0]-u[:,0,0],u[:,0,1],u[:,1,1],u[:,0,2],u[:,0,3],cov]
    if e==81 and v!='Goal':
        values.append((gate[:,0]==worlds[:,0:1]).mean(1))
        columns.append('gate_acc')
    if v=='Teacher':
        dmean=np.asarray(inv(z[:,0].mean(1)))[:,sl]
        values.append(np.abs(dmean-y).mean(1))
        columns.append('decoded_mean_mae')
    return columns,np.stack(values,1),samples

def probe(e,s):
    guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    if e==81:
        g=Game(e,s)
        setup(g)
        actor=Agent('DPT',g.d,g.a,True,g.k*g.h)
        runner=g.make_roll(actor,True)
    else:
        from types import SimpleNamespace
        g=SimpleNamespace(e=80,s=s,k=20,h=75,d=18,sets={})
    data={}
    truth_z={}
    for sp,source in itertools.product(SPLITS,SOURCES):
        if e==81:seq,info=collect(g,runner,source,sp)
        else:
            cached=out(E)/f'{s}_{sp}_{source}.npz'
            for attempt in range(120):
                if cached.exists():break
                guard()
                time.sleep(2)
            with np.load(cached) as cache:
                assert cache['protocol']==digest(PLAN) and cache['es']==ES and cache['seed']==s
                seq=cache['seq']
                truth_z[sp]=cache['ref']
                info={k:cache[k] for k in cache.files if k not in ['seq','ref','es','seed','protocol']}
                g.sets[sp]=dict(world=info['worlds'])
        xx=np.zeros((max(32,len(seq)+31),g.k*g.h,seq.shape[2]),'f')
        xx[:len(seq),:seq.shape[1]]=seq
        data[sp,source]=(xx,info)
        note('prefix',sp,source,len(seq))
    inv,truth=ref(g,truth_z)
    for v,h in arms(e):
        guard()
        m=name(e,v,h)
        score=fn(e,v,h)
        for sid,sp in enumerate(SPLITS):
            dest=raw(E,s,m,sp)
            if dest.exists():continue
            sl=slice(0,2) if e==80 else slice(3,4)
            fields={'oracle_error':np.abs(truth[sp][:,sl]-target(g,sp)).mean(1)}
            for source in SOURCES:
                xx,info=data[sp,source]
                fields.update({source+'_'+k:r for k,r in info.items()})
                n=len(info['goal'])
                for step in (500,1000,1500,2000):
                    p=load_model(file(e,s,v,h,step),OLD if v=='Full' and h in HEADS else PLAN)
                    for phase in ((0,1,2) if step==2000 else (1,)):
                        lengths=np.pad(info['lengths'][:,phase].astype('i'),(0,31 if n else 32))
                        chunks=[]
                        for i in range(0,max(1,n),32):
                            rng=key(ES+sid,i+SOURCES.index(source)*5000)
                            chunks.append(np.asarray(score(p,xx[i:i+32],lengths[i:i+32],rng)))
                        z=np.concatenate(chunks)[:n]
                        assert np.isfinite(z).all()
                        if phase==0:np.testing.assert_array_equal(z[:,0],z[:,1])
                        # Handle an empty source without giving it zero error.
                        w=info['worlds'][info['index']]
                        if n==0:
                            z=np.zeros((1,2,32,DIMS[e][v]),'f')
                            y=np.zeros((1,info['goal'].shape[1]),'f')
                            w=info['worlds'][:1]
                        else:y=info['goal']
                        cols,metrics,ys=stats(e,v,z,y,w,inv)
                        assert np.isfinite(metrics).all()
                        if phase==1:fields[source+f'_step{step}']=metrics[:n]
                        if step==2000:
                            fields[source+f'_stats{phase}']=metrics[:n]
                            fields[source+f'_draws{phase}']=ys[:n]
            write(dest,method=m,seed=s,task=e,split=sp,eval_seed=ES,protocol=digest(PLAN),columns=np.asarray(cols),**fields)
            note('saved',dest.name)
if __name__=='__main__':probe(int(sys.argv[2]),int(sys.argv[1])%100)
