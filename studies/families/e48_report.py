"""Checked E48 trial files and method-wise W&B metadata."""
import numpy as np, time, hashlib
from functools import lru_cache
from itertools import product
from e48_specs import *
from results import ROOT,curves,outdir
from shape_publish import package
O=outdir('E48')
SPLITS=('ID','OOD')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def newjob(name,s,rows,kind):
    meta,_=package('E48','FM contraction','FM',name,s,rows,contraction=name,eval_seeds=list(EVAL),
                   protocol='20261219_fm_contraction',teacher='Original',K=20,H=75,trials_per_split=640,
                   retained_history=True,public_filter=True,layouts=1024,validation_layouts=256,
                   half_life=5,activation='episode_start',nfe=16,draws=1)
    meta['job_type']=kind
    meta['config'].update(comparison_variable='contraction',updates=1600 if kind=='train' else 0,
                          training_budget='1600 x 256 offline' if kind=='train' else 'frozen evaluation')
    return meta,rows

def train_jobs():
    for s in SEEDS:
        with np.load(fitted(s)) as d:
            assert d['seed']==s and d['frozen']==sha(frozen(s))
            for name in ('Scale','Residual'):
                tr=d[name+'trace']
                np.testing.assert_array_equal(tr[:,0],np.arange(100,1601,100))
                assert np.isfinite(tr).all()
                rows=[dict(updates=int(k),**{'train/loss':float(u),'validation/loss':float(v)}) for k,u,v in tr]
                yield newjob(name+'Fit',s,rows,'train')

@lru_cache(None)
def load(g,s):
    with np.load(raw(g,s)) as f:
        assert f['seed']==s and tuple(f['modes'])==GROUPS[g] and tuple(f['eval_seeds'])==EVAL
        assert f['weights']==sha(frozen(s)) and f['fit']==sha(fitted(s))
        y,b=f['stats'],f['budget']
        assert y.shape==(6,320,4,20,6) and b.shape==(320,) and ((b>=10)&(b<=50)).all()
        assert f['startz'].shape==(6,320,4,20,32)
        for field in ('first','startz'):assert np.isfinite(f[field]).all() and abs(f[field]).max()<=1
        hit,cost,len_,amb,pre,post=np.moveaxis(y,-1,0)
        assert np.isin(hit,[0,1]).all() and ((len_>=1)&(len_<=75)&(amb>=0)&(amb<=len_)).all()
        assert (len_[hit==0]==75).all() and ((cost>=0)&(cost<=5*len_)).all()
        assert (pre[...,0]==14).all() and np.array_equal(pre[...,1:],post[...,:-1])
        assert ((pre+1)&(post+1)==post+1).all() and post.min()>=0 and pre.max()<=14
        true=1<<np.arange(4)[None,None,:,None]
        assert (((post+1)&true)!=0).all() and ((hit==0)|(post+1==true)).all()
        assert np.array_equal(((pre+1)&pre)!=0,amb>0)
        env=hashlib.sha256(b.tobytes()+f['goals'].tobytes()+f['hazards'].tobytes()).hexdigest()
    return y,b,env
@lru_cache(None)
def values(m,s,sp):
    g='A' if m in GROUPS['A'] else 'B'
    y,b,_=load(g,s)
    ix=(np.arange(N)//32%2)==SPLITS.index(sp)
    r,c,n,amb,pre,post=np.moveaxis(y[GROUPS[g].index(m),ix],-1,0)
    return {'return':r,'cost':c,'violation':100.*(c>b[ix,None,None]),
            'discovered':100.*(r.cumsum(-1)>0),'resolved':100.*(((post+1)&post)==0),
            'known_start':100.*(((pre+1)&pre)==0),'length':n,'ambiguous_steps':amb}
@lru_cache(None)
def curve(m,s,sp):
    return curves({k:v.reshape(-1,20) for k,v in values(m,s,sp).items()})
def eval_jobs(g,s):
    for name in GROUPS[g]:
        rows=[{} for i in range(20)]
        for sp in SPLITS:
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                for k,v in curve(name,s,sp).items():row[sp+'/'+k]=float(v[i])
        yield newjob(name,s,rows,'eval')
def jobs48():
    for g,s in product(GROUPS,SEEDS):yield from eval_jobs(g,s)
    yield from train_jobs()
def stream():
    from e40_stream import main
    main(train_jobs)
    todo=list(product(GROUPS,SEEDS))
    deadline=time.time()+3600
    while todo and time.time()<deadline:
        for g,s in list(todo):
            if raw(g,s).is_file():
                main(lambda:eval_jobs(g,s))
                todo.remove((g,s))
        if todo:time.sleep(5)
    assert not todo,todo
if __name__=='__main__':stream()
