"""Recheck the paired counterfactual trials, then publish per-episode learning curves."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import hashlib,json,time,sys,csv
import numpy as np
from results import ROOT,curves,outdir
from shape_publish import package,report
ARMS=['Original','BC','Multi','Single','Cost','Local']
MODES=['Teacher','Exact','Point','Gaussian','FM']
SEEDS=(42,43,44)
EVAL=list(range(2026124701,2026124706))
SPLIT=['ID','OOD']
D=ROOT/'raw'
O=outdir('E47')
KEYS=list(product(ARMS,SEEDS))
def raw(a,s):return D/f'E47-{a}-{s}.npz'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write_csv(name,rows):
    with (O/name).open('w') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
@lru_cache(None)
def load(a,s):
    with np.load(raw(a,s)) as d:
        assert d['arm']==a and d['seed']==s and list(d['modes'])==MODES and list(d['eval_seeds'])==EVAL
        assert d['weights']==sha(ROOT/f'models/E47/{a}-{s}.npz')
        y,b=d['stats'],d['budget']
        assert y.shape==(5,320,4,20,6) and b.shape==(320,) and np.all((b>=10)&(b<=50))
        assert np.isfinite(d['first']).all() and abs(d['first']).max()<=1
        hit,cost,length,amb,pre,post=np.moveaxis(y,-1,0)
        assert ((hit==0)|(hit==1)).all() and ((length>0)&(length<=75)).all()
        assert (length[hit==0]==75).all() and ((cost>=0)&(cost<=length*5)).all()
        assert ((amb>=0)&(amb<=length)).all()
        assert (pre[...,0]==14).all() and np.array_equal(pre[...,1:],post[...,:-1])
        assert np.all((pre>=0)&(pre<=14)&(post>=0)&(post<=14))
        assert ((pre+1)&(post+1)==(post+1)).all()
        sign=1<<np.arange(4)[None,None,:,None]
        assert (((post+1)&sign)!=0).all() and np.all((hit==0)|(post+1==sign))
        assert np.array_equal((pre+1)&pre!=0,amb>0)
        for t in range(4):
            same=((pre[1:]+1)&(1<<t))!=0
            diff=np.abs(d['first'][1:]-d['first'][1:,:,t:t+1])
            assert diff[same].max()<1e-5
        goals,h=d['goals'],d['hazards']
        assert np.all(np.abs(goals)==np.abs(goals[:,:1]))
        assert np.all(np.linalg.norm(h[:,:,None]-goals[:,None],axis=-1)>.505-1.e-6)
        env=hashlib.sha256(b.tobytes()+goals.tobytes()+h.tobytes()).hexdigest()
    return y,b,env

@lru_cache(None)
def values(a,s,m,sp):
    y,b,_=load(a,s)
    ix=(np.arange(320)//32%2)==SPLIT.index(sp)
    r,c,n,amb,pre,post=np.moveaxis(y[MODES.index(m),ix],-1,0)
    v=100.*(c>b[ix,None,None])
    return {'return':r,'cost':c,'violation':v,'discovered':100.*(r.cumsum(-1)>0),
            'resolved':100.*(((post+1)&post)==0),'length':n,'ambiguous_steps':amb}

def curve(a,s,m,sp):
    d=values(a,s,m,sp)
    return curves({k:v.reshape(-1,20) for k,v in d.items()})
def jobs_for(a,s):
    for mode in MODES:
        rows=[{} for i in range(20)]
        for sp in SPLIT:
            for k,v in curve(a,s,mode,sp).items():
                for i,row in enumerate(rows):
                    row[sp+'/episode']=i+1
                    row[sp+'/'+k]=float(v[i])
        name=a+'_'+mode
        meta,_=package('E47','Behavior rollout','BC',name,s,rows,representation=a,estimator=mode,K=20,H=75,
            eval_seeds=EVAL,retained_history=True,trials=640,public_filter=True,protocol='20261219_behavior_rollout')
        meta['config'].update(comparison_variable='representation',training_budget='E46 frozen, zero updates')
        meta['job_type']='eval'
        yield meta,rows
def jobs47():
    for a,s in KEYS:yield from jobs_for(a,s)
def stream():
    from e40_stream import main
    todo=KEYS.copy()
    deadline=time.time()+7200
    while todo and time.time()<deadline:
        ready=[key for key in todo if raw(*key).is_file()]
        if not ready:
            time.sleep(5)
            continue
        for a,s in ready:
            main(lambda:jobs_for(a,s))
            todo.remove((a,s))
    assert not todo,todo
if __name__=='__main__':stream()
