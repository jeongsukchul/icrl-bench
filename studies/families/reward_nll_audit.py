"""Posthoc Gaussian loss components on the same reconstructed successful prefixes."""
import json
import numpy as np
import jax
import jax.numpy as j
from reward_fit import PLAN, load_model, modeldir, Read, SEEDS, encode, out
from reward_audit import data

@jax.jit
def read(p,x,mask):
    m=encode(p["estmem"],x)
    w=p["est"]["params"]
    q=j.broadcast_to(w["query"],(len(x),4,32))
    h=Read().apply({'params':w['read']},q,m,mask)
    q=j.ones((len(x),1,5))@w['inp']['kernel'] + w['inp']['bias']
    v=Read().apply({'params':w['velocity']},q,h,j.ones(h.shape[:2],bool))
    u=v[:,0]@w['out']['kernel']+w['out']['bias']
    return u[:,1:5],j.clip(u[:,5:],-4,1)

def stats(seed):
    x,_,_,z,_,end=data(81,seed)
    t=np.where((x[:,:,-1]==1).any(1),(x[:,:,-1]==1).argmax(1),end)
    ids=np.flatnonzero(t<end-1)
    n=len(ids)
    pad=np.zeros((384,1500,14),'f')
    pad[:n,:x.shape[1]]=x[ids]
    mask=np.zeros((384,1500),bool)
    mask[:n]=np.arange(1500)[None]<=t[ids,None]
    ans=[]
    for step in (500,1000,1500,2000):
        f=modeldir(123,seed)/('HiddenRouteGaussian'+(str(step) if step<2000 else '')+'.msgpack')
        p=load_model(f,PLAN)
        mu,ls=[np.array(v[:n]) for v in read(p,pad,mask)]
        err=mu-z[ids]
        loss=ls+.5*(err*np.exp(-ls))**2
        g=np.abs(err*np.exp(-2*ls))
        for k,sl in [('gate',slice(0,3)),('y',slice(3,4))]:
            row=dict(seed=seed,step=step,part=k,n=n,mu_mae=float(np.abs(err[:,sl]).mean()),
                     sd=float(np.exp(ls[:,sl]).mean()),floor=float((ls[:,sl]==-4).mean()),
                     nll=float(loss[:,sl].mean()),abs_dmu=float(g[:,sl].mean()))
            ans.append(row)
    return ans

if __name__=='__main__':
    assert jax.default_backend()=='cpu'
    rows=sum([stats(s) for s in SEEDS],[])
    (out(123)/'audit'/'nll.json').write_text(json.dumps(rows,indent=1))
    for step in (500,1000,1500,2000):
        for part in ['gate','y']:
            print(step,part,np.mean([[r[k] for k in ['mu_mae','sd','floor','nll','abs_dmu']] for r in rows if r['step']==step and r['part']==part],0))
