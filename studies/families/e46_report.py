"""Archive validation and W&B records for E46. One head per run."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import time,csv,sys
from shape_publish import ROOT,package,report,outdir
from itertools import product
D=ROOT/'raw'
ARM=('BC','Single','Multi','Cost','Local','Original')
EST=('Point','Gaussian','FM')
SP=('ID','OOD')
SEEDS=(42,43,44)
KEYS=list(product(ARM,EST,SEEDS))
def raw(a,m,s):return D/f'E46-{a}-{m}-{s}.npz'

@lru_cache(None)
def job(a,m,s):
    with np.load(raw(a,m,s)) as f:
        trace=f['trace']
        teacher=f['teacher']
        assert trace.shape==(16,3)
        assert teacher.shape==((0 if a=='Original' else 12),6)
        assert np.array_equal(trace[:,0],np.arange(1,17)*100)
        assert np.isfinite(trace).all() and np.isfinite(teacher).all()
        rows=[]
        for i,(step,train,val) in enumerate(trace):
            row={'updates':int(step),'train/loss':float(train),'validation/loss':float(val)}
            if i<len(teacher):
                row.update({'teacher/'+name:float(v) for name,v in zip(('updates','actor','cost','metric','val_actor','val_cost'),teacher[i])})
            rows.append(row)
        for k in ['score','nearest','actor_mse','cost_mse']:
            y=f[k]
            assert y.shape==((320,6) if k in ['score','nearest'] else (320,))
            assert np.isfinite(y).all() and y.min()>-1e-7
            for n,split in enumerate(SP):
                rows[-1][split+'/'+k]=float(y[np.arange(320)//32%2==n].mean())
        meta,_=package('E46','Behavior alignment','BC',a+'_'+m,s,rows,representation=a,estimator=m,
                       teacher_updates=len(teacher)*100,protocol='20261219_behavior_pilot',eval_seeds=list(range(2026121791,2026121796)))
        meta['config'].update(updates=1600,training_budget='1600 head updates, shared offline teacher per representation and seed')
        return meta,rows

def jobs46():
    for key in KEYS:yield job(*key)
def stream():
    from e40_stream import main
    todo=KEYS.copy()
    deadline=time.time()+1200
    while todo and time.time()<deadline:
        ready=[key for key in todo if raw(*key).is_file()]
        if not ready:
            time.sleep(4)
            continue
        main(lambda: (job(*key) for key in ready))
        todo=[k for k in todo if k not in ready]
    assert not todo,todo
if __name__=='__main__':stream()
