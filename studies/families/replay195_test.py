"""CPU contract test using the archived baseline weights only. No gradient updates."""
import numpy as np
import jax.numpy as j
from parity_run import Matched,encode,key,load_model
from official_env import Alchemy,mask
from replay195 import verify
from parity_spec import *

def test():
    assert evaluation_seed(195)==evaluation_seed(177)
    for s in SEEDS:verify(s)
    s=42
    game=Alchemy(s)
    d=modeldir(177,s)
    with np.load(d/'stage9.npz') as a:
        x,q,t=[a[str(i)] for i in (0,1,4)]
    rows=np.arange(0,160,21)
    cutoff=t[rows,None]
    x=x[rows//20]
    q=q[rows]
    public=np.arange(200)<cutoff
    v=j.asarray(np.where(public[...,None],x,111*np.ones_like(x)))
    checks={}
    for m in methods(195):
        ag=Matched(game,m)
        assert ag.alchemy and ag.length==200 and ag.est
        p=load_model(d/((m if m!='FM' else 'FMReplay')+'.msgpack'),PLAN)
        def read(a):
            return ag.logits(p,encode(p['polmem'],a),j.asarray(public),j.asarray(q),key(s,10))
        l,z=read(j.asarray(x));l2,z2=read(v)
        np.testing.assert_array_equal(l,l2)
        np.testing.assert_array_equal(z,z2)
        np.testing.assert_array_equal(l>-1e8,mask(j.asarray(q)))
        assert l.shape==(8,40) and z.shape==(8,1,69)
        checks[m]=True
        print(m,'mask and causality OK',flush=True)
    write(out(195)/'causality.json',source='E177 weights for contract check only',matched=checks)
if __name__=='__main__':test()
