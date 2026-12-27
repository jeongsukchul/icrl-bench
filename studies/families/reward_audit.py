"""Posthoc E123 checkpoint audit on CPU. No optimizer or policy rollouts."""
from pathlib import Path
import json
import hashlib
import numpy as np
from reward_transfer import TASK, SEEDS, HEADS, SOURCES, SPLITS, raw, modeldir, out, digest, REPO, ROOT

def held_out():
    rows=[]
    for e,task in TASK.items():
        for s in SEEDS:
            for head in HEADS[:3]:
                for sp in SPLITS:
                    with np.load(raw(123,s,task+head,sp)) as f:
                        for src in SOURCES:
                            y=f[src+'_goal']
                            if not len(y):continue
                            for k in [0,1]:
                                a=f[f'{src}_samples_{k}'].astype(float)
                                for j,label in enumerate(('original','masked','shift')):
                                    z=a[:,j]
                                    mu=z.mean(1)
                                    sd=z.std(1)
                                    b=(mu-y)**2
                                    v=sd**2
                                    mse=((z-y[:,None])**2).mean()
                                    np.testing.assert_allclose(mse,(b+v).mean())
                                    row=dict(task=task,seed=s,head=head,split=sp,source=src,k=k,condition=label,n=len(y),
                                         mu_mae=np.abs(mu-y).mean(),sd=sd.mean(),mse=mse,b2=b.mean(),v=v.mean(),
                                         mean_move=np.abs(mu-a[:,0].mean(1)).mean(),mae=np.abs(z-y[:,None]).mean())
                                    if e==81:row.update(corr=np.corrcoef(mu.ravel(),y.ravel())[0,1])
                                    rows.append(row)
    return rows

def data(e,s):
    from prefix_run import Game,archive,compact
    if e==80:
        from e30_train import dataset
        data,part,_=dataset()
        idx=part['train']
        a=data['frames'][idx]
        q=a[:,:,:27]
        feed=np.roll(a[:,:,27:],-1,axis=1)
        x=np.concatenate((q,feed[:,:,5:7],feed[:,:,3:5],feed[:,:,1:3],feed[:,:,:1]),-1)
        return compact((x,q,q[:,:,:1],data['valid'][idx]),data['z'][idx],75)
    return archive(Game(e,s))

def attention(p,x):
    from scipy.special import expit
    def dense(a,w):return a@w['kernel']+w['bias']
    w=p['estmem']['params']
    v=dense(x,w['Dense_1'])
    mem=dense(v*expit(v),w['Dense_0'])
    w=p['est']['params']
    q=w['query'][0]
    r=w['read']
    ln=r['LayerNorm_0']
    q=(q-q.mean(-1,keepdims=True))/np.sqrt(q.var(-1,keepdims=True)+1e-6)
    q=dense(q*ln['scale']+ln['bias'],r['Dense_0'])
    return np.einsum('nlhd,qhd->nlqh',mem[:,:,:16].reshape(*x.shape[:2],2,8),q.reshape(4,2,8))/np.sqrt(8)

def analyze(e,s):
    from flax.serialization import msgpack_restore
    from scipy.special import softmax
    task=TASK[e]
    folder=modeldir(123,s)
    xs=data(e,s)
    x,_,_,z,_,end=xs
    meta=json.loads((folder/(task+'FM.input.json')).read_text())
    h=hashlib.sha256()
    for u in xs:h.update(np.ascontiguousarray(u))
    hit=(x[:,:,-1]==1)&(np.arange(x.shape[1])[None]<end[:,None])
    first=np.where(hit.any(1),hit.argmax(1),end)
    frac=np.maximum(0,end-first-1)/end
    info=dict(task=task,seed=s,exact=h.hexdigest()==meta['sha256'],steps=int(end.sum()),saved=meta['n_steps'],hit=hit.sum()/end.sum(),seen=frac.mean(),any=hit.any(1).mean())
    print(info,flush=True)
    keep=np.where(first<end-1)[0]
    first=first[keep]
    lengths=first+1
    assert len(keep)>0
    x=x[keep,:max(lengths)]
    results=[]
    for m in HEADS[:3]:
        file=folder/(task+m+'.msgpack')
        assert digest(file)==json.loads(file.with_suffix('.json').read_text())['sha']
        p=msgpack_restore(file.read_bytes())
        parts=[]
        for i in range(0,len(x),128):
            a=x[i:i+128]
            fi=first[i:i+128]
            logit=attention(p,a)
            mask=np.arange(a.shape[1])[None,:]<=fi[:,None]
            weight=softmax(np.where(mask[:,:,None,None],logit,-np.inf),1)
            tx=weight[np.arange(len(a)),fi].reshape(len(a),8)
            parts.append(tx)
        tx=np.concatenate(parts)
        results.append(dict(task=task,seed=s,head=m,n=len(tx),marked=tx.mean(),best_slot=tx.mean(0).max(),peak=tx.max(1).mean(),uniform=(1/lengths).mean()))
    print('peak',[(r['head'],round(r['peak'],5)) for r in results],flush=True)
    return info,results

if __name__=='__main__':
    import sys
    path=out(123)/'audit'
    path.mkdir(exist_ok=True)
    if len(sys.argv)==1:
        (path/'split.json').write_text(json.dumps(held_out(),indent=1))
    for e in map(int,sys.argv[1:]):
        for s in (SEEDS if e!=80 else [42]):
            info,results=analyze(e,s)
            (path/f'{e}_{s}.json').write_text(json.dumps([info,results],indent=1))
