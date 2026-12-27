"""Post hoc CPU checkpoint readout on reconstructed training inputs only."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax

from reward_audit import data, attention, analyze
from reward_fit import net, model, encode, out, TASK, SEEDS, HEADS, j, jax

@lru_cache(None)
def infer(e,m):
    est=net(e,m)
    @jax.jit
    def f(p,x,ok,eps):
        mem=encode(p['estmem'],x)
        return est.apply(p['est'],mem,ok,jax.random.PRNGKey(78),32,noise=eps)
    return f

def readout(e,s):
    x,_,_,z,_,end=data(e,s)
    first=np.where((x[:,:,-1]==1).any(1),(x[:,:,-1]==1).argmax(1),end)
    ix=np.flatnonzero(first<end-1)
    t=first[ix]
    seq=x[ix,:t.max()+1]
    truth=z[ix]
    score=slice(3,4) if e==81 else slice(0,2)
    rng=np.random.default_rng(s)
    eps=rng.normal(size=(len(ix),32,z.shape[-1])).astype('f')
    width=1500
    valid=np.arange(seq.shape[1])[None]<=t[:,None]
    truecross=valid & (seq[:,:,4]>0) & (seq[:,:,9]==.5) & (seq[:,:,11]==0) if e==81 else None
    rows=[]
    for m in HEADS[:3]:
        p=model(e,s,m)
        stash=[]
        for i in range(0,len(ix),64):
            sl=slice(i,i+64)
            a=seq[sl]
            b=a.copy()
            b[:,:,-1]=0
            # Only the first +1 exists inside the prefix. Other rewards are zero.
            pair=np.concatenate((a,b))
            visible=np.tile(valid[sl],(2,1))
            prob=softmax(np.where(visible[:,:,None,None],attention(p,pair),-np.inf),1)
            mark=prob[np.arange(len(pair)),np.tile(t[sl],2)].reshape(len(pair),8)
            pad=np.zeros((128,width,a.shape[-1]),np.float32)
            ok=np.zeros((128,width),bool)
            pad[:len(pair),:a.shape[1]]=pair
            ok[:len(pair),:a.shape[1]]=visible
            noise=np.zeros((128,32,z.shape[-1]),np.float32)
            noise[:len(pair)]=np.tile(eps[sl],(2,1,1))
            pred=np.asarray(infer(e,m)(p,pad,ok,noise))[:len(pair)]
            y=pred[:,:,score]
            metrics=[mark.max(1),mark.mean(1),np.abs(y-np.tile(truth[sl,score],(2,1))[:,None,:]).mean((1,2)),
                     np.abs(y.mean(1)-np.tile(truth[sl,score],(2,1))).mean(1),y.std(1).mean(1)]
            if e==81:
                gate=pred[:,:,:3]
                label=np.tile(truth[sl,:3],(2,1))
                metrics.extend([(gate.argmax(2)==label.argmax(1)[:,None]).mean(1),np.abs(gate-label[:,None]).mean((1,2)),
                                gate.std(1).mean(1),(prob*np.tile(truecross[sl],(2,1))[:,:,None,None]).sum(1).max((1,2))])
            stash.append(np.stack(np.split(np.stack(metrics,1),2)))
        ans=np.concatenate(stash,axis=1)
        for i,cond in enumerate(('real','mask')):
            keys=['peak','mean','mae','mu_error','sd','gate_acc','gate_mae','gate_sd','cross_peak']
            row=dict(task=TASK[e],seed=s,head=m,n=len(ix),cond=cond,**dict(zip(keys,ans[i].mean(0))))
            print(TASK[e],s,m,cond,np.round(ans[i].mean(0),3),flush=True)
            rows.append(row)
    return rows

if __name__=='__main__':
    assert jax.default_backend()=='cpu'
    path=out(123)/'audit'
    for e in [81,80]:
        for s in SEEDS:
            rows=readout(e,s)
            (path/f'read_{e}_{s}.json').write_text(json.dumps(rows,indent=1))
