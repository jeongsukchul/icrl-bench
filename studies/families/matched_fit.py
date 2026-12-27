"""One immutable ASTEROID pool per seed, with two matched exposure schedules."""
import hashlib
from matched_spec import *

class Order:
    protocol=PLAN
    cache_online=True
    def __init__(self,i,s,m):
        self.folder=self.inputs=modeldir(i,s)
        self.i=i
        self.replay=m!='ASTEROID'
        self.full=m in REPLAY
        cfg=guard(i)
        if self.full:
            n=cfg['labels']
            rng=np.random.default_rng([s,BASE[i],231])
            idx=np.concatenate([rng.permutation(n) for _ in range((256000+n-1)//n)])[:256000]
            assert np.ptp(np.bincount(idx,minlength=n))<=1
            self.batches=[idx[64*(4000*a//cfg['K']):64*(4000*(a+1)//cfg['K'])] for a in range(cfg['K'])]
            self.signature=hashlib.sha256(idx.tobytes()).hexdigest()
    def check(self):guard(self.i)

def prove(i,s,g):
    e=BASE[i]
    _,_,k,h,b,t,_=TASK[e]
    d=modeldir(i,s)
    c=guard(i)
    new=read(d/'ASTEROID.json')
    old=read(modeldir(e,s)/'ASTEROID.json')
    assert new['sha']==digest(d/'ASTEROID.msgpack') and new['protocol']==c['protocol']
    assert c['weights'][f'{s}/ASTEROID']==old['sha']
    cov=read(d/'ASTEROID.coverage')
    assert cov['labels']==b*t*k and cov['assignment']==read(modeldir(e,s)/'ASTEROID.coverage')['assignment']
    z=g.target()
    cache={}
    for j in range(k):
        path=d/f'stage{j}.npz'
        ids=np.random.default_rng([s,177,j]).permutation(g.ntrain)[:b]
        with np.load(path) as f:
            x,q,y,targets,times=(f[str(a)] for a in range(5))
            assert x.shape[0]==b and len(q)==len(y)==len(times)==b*t
            assert np.isfinite(x).all() and np.isfinite(y).all()
            assert (times>=0).all() and (times<x.shape[1]).all()
            assert (np.diff(times.reshape(b,t),axis=1)>0).all()
            np.testing.assert_array_equal(x[np.arange(b*t)//t,times,:q.shape[1]],q)
            np.testing.assert_array_equal(targets,np.asarray(z)[ids])
            if e!=191:assert (times//h==j).all()
        cache[path.name]=digest(path)
    proof=dict(cache=cache,collector=new['sha'],exact=new['sha']==old['sha'],labels=cov['labels'],
               assignment=cov['assignment'],uniform=Order(i,s,'Replay').signature,original=old['sha'])
    path=d/'history.json'
    if path.exists():assert proof==read(path)
    else:write(path,**proof)

def history(i,s):
    folder=modeldir(i,s)
    proof=read(folder/'history.json')
    assert len(proof['cache'])==config(i)['K']
    for name,sha in proof['cache'].items():assert sha==digest(folder/name)
    assert digest(folder/'ASTEROID.msgpack')==proof['collector']
    return proof

def fit(i,s,m,c):
    from parity_world import make
    from parity_run import Matched,train
    e=BASE[i]
    assert e in (191,180,181,185)
    order=Order(i,s,m)
    g=make(e,s)
    ag=Matched(g,'DPT' if m=='Replay' else m.removesuffix('Stage'))
    if order.replay:history(i,s)
    p=train(g,e,s,m,ag,order)
    if not order.replay:prove(i,s,g)
    proof=history(i,s)
    cov=read(order.folder/(m+'.coverage'))
    assert cov['labels']==c['labels'] and cov['assignment']==proof['uniform' if order.full else 'assignment']
    return g,ag,p
