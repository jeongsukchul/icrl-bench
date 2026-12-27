"""Matched ASTEROID buffers and learned public event memories."""
import hashlib
import sys
import time
import jax
import jax.numpy as j
import numpy as np
import optax
from flax import linen as nn
from prefix_model import Policy
from parity_run import Matched, train
from intervention_run import schedule,game
from success_spec import *

class OutcomePolicy(nn.Module):
    actions:int
    continuous:bool
    omit:int=-1
    def setup(self):
        self.score=nn.Dense(2)
        self.base=Policy(self.actions,self.continuous)
    def scores(self,mem):
        return self.score(mem)
    def summaries(self,mem,mask):
        scores=self.scores(mem)
        weights=nn.softmax(j.where(mask[:,:,None],scores,-1e8),axis=1)*mask[:,:,None]
        summary=j.einsum('blk,bld->bkd',weights,mem)
        if self.omit>=0:summary=summary.at[:,self.omit].set(0.)
        return summary
    def __call__(self,mem,mask,q,z):
        summary=self.summaries(mem,mask)
        return self.base(mem,mask,j.concatenate((q,summary.reshape(len(q),-1)),1),z)

def events(x,alchemy):
    hit=x[:,:,-1]==1 if alchemy else x[:,:,-1]>0
    if alchemy:
        # One-hot commands 1,14,27 submit a stone. +15 is stored divided by 15.
        end=x[:,:,42:69:13].sum(-1)>0
    else:end=x[:,:,-2]>0
    return j.stack([hit,end&~hit],-1).astype(j.float32)

class Remember(Matched):
    def __init__(self,g,m):
        super().__init__(g,'DPT')
        self.scale=.1 if m=='Memory' else 0.
        self.policy=OutcomePolicy(g.a,self.policy.continuous,ABLATE.index(m) if m in ABLATE else -1)
    def event_loss(self,p,mem,mask,x):
        logits=self.policy.apply(p['policy'],mem,method=self.policy.scores)
        y=events(x,self.alchemy)
        ce=optax.sigmoid_binary_cross_entropy(logits,y)
        def mean(w):
            w=w*mask[:,:,None]
            return (ce*w).sum((0,1))/j.maximum(w.sum((0,1)),1.)
        return self.scale*.5*(mean(y)+mean(1-y)).mean()

def stratify(s,post,amount):
    rng=np.random.default_rng([s,20261221])
    def cycle(idx,count):
        assert 0<len(idx)<=4000*count
        a=np.concatenate([rng.permutation(idx) for _ in range((4000*count+len(idx)-1)//len(idx))])
        return a[:4000*count].reshape(4000,count)
    idx=np.hstack((cycle(np.flatnonzero(post),amount),cycle(np.flatnonzero(~post),64-amount)))
    idx=rng.permuted(idx,axis=1)
    assert np.bincount(idx.ravel(),minlength=len(post)).min()>0
    assert np.all(post[idx].sum(1)==amount)
    return idx

class Exposure:
    protocol=PLAN
    cache_online=True
    def __init__(self,i,s,m,g):
        self.i=i
        self.folder=modeldir(i,s)
        self.inputs=origin(i,s)
        self.replay=self.full=m not in ('DPT','ASTEROID')
        if not self.replay:return
        sig,_,_,idx=schedule(g,s)
        files={}
        post=[]
        for k in range(g.k):
            src=self.inputs/f'stage{k}.npz'
            files[src.name]=digest(src)
            with np.load(src) as f:
                x,q,y,z,t=[f[str(u)] for u in range(5)]
            ids=np.random.default_rng([s,177,k]).permutation(g.ntrain)[:64]
            np.testing.assert_array_equal(z,g.target()[ids])
            row=np.arange(len(t))//(len(t)//64)
            np.testing.assert_array_equal(x[row,t,:q.shape[1]],q)
            hit=x[:,:,-1]==1 if g.e==177 else x[:,:,-1]>0
            before=np.c_[np.zeros(len(x),bool),np.maximum.accumulate(hit,axis=1)]
            post.extend(before[row,t])
        if i in DOSE:idx=stratify(s,np.array(post),48 if m=='Post75' else 16)
        sha=hashlib.sha256(idx.tobytes()).hexdigest()
        if i not in VALID:
            ref=json.loads((modeldir(refs(i)['Replay'],s)/'Replay.order').read_text())
            assert files==ref['source'] and sig==ref['original']
            if i not in DOSE:assert sha==ref['ordered']
        write(self.folder/(m+'.order'),ordered=sha,source=files,post_count=int(sum(post)),
              post_used=int(np.asarray(post)[idx].sum()),unique=int(np.unique(idx).size))
        self.batches=idx.reshape(g.k,-1,64)
    def check(self):guard(self.i)

def task(i,s):
    e=BASE[i]
    g=game(e,s-10 if i==208 else s)
    if i in VALID:
        for sp in SPLITS:
            path=out(i)/(sp+'.npz')
            assert digest(path)==json.loads((out(i)/'worlds.json').read_text())[sp]
            with np.load(path) as f:g.sets[sp]=dict(f)
    return g

def agent(g,m):
    if m in ('Memory','PlainMemory',*ABLATE):return Remember(g,m)
    return Matched(g,m if m in METHODS else 'DPT')

def run(i,s,m):
    guard(i)
    assert s in seeds(i) and m in jobs(i) and i not in FORK
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g=task(i,s)
    ag=agent(g,m)
    params=train(g,BASE[i],s,m,ag,Exposure(i,s,m,g))
    for name in products(m):
        roll=g.make_roll(ag if name==m else agent(g,name),False)
        for sp in SPLITS:
            guard(i)
            path=raw(i,s,name,sp)
            if path.exists():continue
            tic=time.monotonic()
            blocks=[roll(params,sp,np.arange(u,u+128),g.k,0,es(i)+u) for u in range(0,g.n,128)]
            r,c,y,l=[np.concatenate(x) for x in zip(*blocks)]
            w=g.sets[sp]
            data={k:w[k] for k in ('world','starts','keys','source','pots','stones') if k in w}
            if g.e==177:data.update(g.extra)
            else:data.update(cost=c,budget=w.get('budget',np.zeros(g.n)))
            write(path,seed=s,method=name,eval_seed=es(i),split=sp,protocol=digest(PLAN),
                  reward=r,success=y,length=l,seconds=time.monotonic()-tic,**data)
            note('saved',path.name)
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1])%100,sys.argv[3])
