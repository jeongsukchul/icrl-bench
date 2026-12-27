"""Agreement with original public memory, as-of boundaries and incremental readout."""
import jax.numpy as j
import numpy as np
from evidence_spec import *
from evidence_agent import augment,snapshot,public,DirectMemory

def test_prefix():
    for i in BASE:
        e=env(i)
        _,n,k,h,_,_,d,*_=TASKS[e]
        with np.load(modeldir(SOURCE[source(i)],42)/'attempts.npz') as f:
            x=f['x'][:16]
            l=f['length'][:16]
        v,m=snapshot(e,x,l)
        qlen={81:7,80:27,90:5,86:15}[e]
        valid=np.arange(h)<l[...,None]
        a=augment(e,k,x.reshape(16,k*h,-1),x[...,:qlen].reshape(16,k*h,-1),valid.reshape(16,-1))
        ext=a[...,qlen:].reshape(16,k,h,-1)
        known=np.concatenate([v,m],2)
        np.testing.assert_allclose(ext[valid],np.broadcast_to(known[:,:,None],ext.shape)[valid],atol=1.e-6)
        for ep in (0,k//2,k-1):
            _,_,value,mask=public(e,j.array(x),j.array(l),j.full((16,),ep),None)
            np.testing.assert_array_equal(m[:,ep],mask)
            np.testing.assert_allclose(v[:,ep],value,atol=1.e-6)
        print(i,'memory OK',int(m.sum()))
if __name__=='__main__':test_prefix()
