"""Fixed public prefixes from the offline training distribution. No simulator scoring."""
import sys
import numpy as np
import jax
import jax.numpy as j
from prefix_run import Game,archive,compact,batch_at,Agent,encode,load_model,key
from prefix_spec import *
from screen_spec import peaks

def prefix_bank(g):
    # Same first eight offline trials, independent of the actor being inspected.
    if g.e in (80,89):
        x,q,y,z,_,hi=archive(g)
        data=tuple(np.ascontiguousarray(v[:8]) for v in (x,q,y,z,hi,hi))
    else:
        sample=g.make_roll(None,True,True)(None,'train',np.arange(8),g.k,0,1000*g.s)
        data=compact(sample,g.target()[:8],g.h)
    ep=np.rint(data[1][:,:,-1 if g.e in (80,82,86,87) else -2]*g.k).astype(int)
    valid=np.arange(ep.shape[1])[None]<data[-1][:,None]
    starts=np.array([np.argmax(valid&(ep==i),1) for i in range(g.k)])
    assert np.all(np.diff(starts,axis=0)>0)
    return jax.device_put(data),starts

def measure(g,data,starts,b,c):
    e,s=g.e,g.s
    ag=Agent(b,g.d,g.a,e in CONT,g.l if c=='Short' else g.k*g.h)
    params=load_model(modeldir(e,s)/(b+c+'.msgpack'))
    if ag.est:params.update(load_model(modeldir(e,s)/('Fit'+ag.kind+c+'.msgpack')))
    @jax.jit
    def inspect(p,ts,rng):
        x,mask,q,gt,y=batch_at(data,j.arange(len(ts)),ts,ag.length)
        pm=encode(p['polmem'],x)
        noise=jax.random.normal(rng,(len(x),64,g.d))
        def predictions(mask):
            if ag.est:
                z=ag.est.apply(p['est'],encode(p['estmem'],x),mask,rng,64,noise=noise)
            else:z=j.zeros((len(x),1,0))
            def single(z):
                action=ag.policy.apply(p['policy'],pm,mask,q,z[:,None] if ag.est else j.zeros((len(x),0,1)))
                return action if e in CONT else jax.nn.softmax(action)
            return z,jax.lax.map(single,z.swapaxes(0,1)).swapaxes(0,1)
        z,a=predictions(mask)
        _,recent=predictions(mask&(j.arange(ag.length)[None]>=ag.length-g.l))
        pred=a.mean(1)
        return (z,a,j.square(a-recent).sum(-1).mean(),
            j.square(pred-y).mean() if e in CONT else (pred.argmax(-1)!=y).mean(),
            j.square(z-gt[:,None]).mean() if ag.est else j.float32(0))
    rows=[]
    for i,t in enumerate(starts):
        z,a,change,err,mse=map(np.asarray,inspect(params,t,key(s,i+8831)))
        row={'episode':i+1,'action_shift':float(change),'action_error':float(err)}
        if ag.est:
            row['sample_mse']=float(mse)
            for name,w in [('latent',z),('action',a)]:
                row[name+'_variance']=float(w.var(1).sum(-1).mean())
                row[name+'_peak_fraction']=float(peaks(w[:,:,0]).mean())
        rows.append(row)
    if c=='Short':assert max(r['action_shift'] for r in rows)<1e-6
    write(modeldir(e,s)/(b+c+'.diag.json'),rows=rows,protocol=digest(SPEC))
    note(e,s,b,c,'checked')
if __name__=='__main__':
    e,s=map(int,sys.argv[1:])
    g=Game(e,s)
    data,t=prefix_bank(g)
    for b in bases(e)[:5]:
        for c in cases(e):
            if not (modeldir(e,s)/(b+c+'.diag.json')).exists():measure(g,data,t,b,c)
    if e in ROOM:
        from prefix_grid_control import probe
        probe(e,s)
