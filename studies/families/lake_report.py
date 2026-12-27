"""Match E210 against E190 on the same held-out maps and slip realizations."""
import fcntl
from lake_replay import source,read
from parity_spec import *
from results import curves
import numpy as np

def references(anchors,add,per,fmt,main):
    from parity_finish import validate
    hashes=read(out(190)/'check.json')['sha256']
    for m in METHODS:
        group=[]
        label='Fixed'+m if m in METHODS[2:] else m
        for s in SEEDS:
            _,arr=validate(190,m,s,anchors)
            group.append(arr)
            assert read(modeldir(190,s)/(m+'.coverage'))['assignment']==source(s)['assignment']
            for sp in splits(190):
                f=raw(190,s,m,sp)
                assert digest(f)==hashes[f.name]
                per.append(f'|{sp}|{label}|{s}|'+fmt(curves(arr[sp]),main)+'|')
        for sp in splits(190):add(sp,label,[z[sp] for z in group])
    write(out(210)/'proof.json',collectors={s:source(s) for s in SEEDS},reference_hashes=hashes)
    return True

def contrasts(compare,val,delta):
    for m in METHODS[2:]:
        compare(m+'−Fixed'+m,val(m)-val('Fixed'+m))
        if m!='Point':compare(m+'−Point',val(m)-val('Point'))
    fixed=np.mean([val('Fixed'+m) for m in METHODS[3:]],0)-val('FixedPoint')
    compare('distribution mean−Point: difference before and after the history change',delta-fixed)

def explain():
    return ('The Fixed family of [E190](E190.md) is the four existing estimators trained on random-action histories. DPT and ASTEROID are also taken from E190. '
            'E210 restored, per seed, the first-stage demonstrations of ASTEROID and the Student histories of the following 9 stages, shared by the four methods. '
            'The original history files are missing, so a direct check was not possible. Agreement of the model SHA256, per-stage loss and collection amount, and batch hashes was verified for the three seeds. '
            '[Restoration check](E210/proof.json) · A map change is Map, action invalidation is Slip, and the condition applying both is OOD. '
            'Swapping the history also changes the query states and expert labels. Each policy builds its history with its own actions at evaluation. '
            'The ground-truth shortest path is used only for estimator training. Distribution mean is the mean cumulative Return of the three methods. Existing evaluation maps were reused.')

if __name__=='__main__':
    from parity_finish import watch
    with (ROOT/'logs/E210-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch([210])
