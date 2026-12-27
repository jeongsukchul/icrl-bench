import numpy as np
import jax
import jax.numpy as j
from valid_agent import repair,pick,score
from valid_spec import choices,previous,modeldir,out
from count_validity import violations
from prefix_run import load_model

def test():
    net=load_model(modeldir(159,42)/'FitEvidence.msgpack',out(159)/'registered.md')
    z=previous(42,'FM',4,'ID')['draws'][:16,0]
    z[0]=0
    z[1]=1
    fixed=np.asarray(jax.jit(repair)(j.array(z)))
    assert np.isfinite(fixed).all() and not violations(fixed)[0].any()
    np.testing.assert_array_equal(fixed,repair(j.array(fixed)))
    with np.load(modeldir(131,42)/'attempts.npz') as data:
        x=data['x'][:16]
        l=data['length'][:16]
    l[:,2:]=0
    v=np.asarray(jax.jit(score)(net,j.array(x),j.array(l),j.array(fixed)))
    x[:,2:]=100.
    np.testing.assert_allclose(v,jax.jit(score)(net,j.array(x),j.array(l),j.array(fixed)),atol=1e-5)
    for a,b in [(z,False),(fixed,True)]:
        y,idx=pick(j.array(a),j.array(v),b)
        y_,ix,_=choices(a,v,b)
        np.testing.assert_array_equal(idx,ix)
        np.testing.assert_array_equal(y,y_)
        if b:assert not violations(y_)[0].any()
    print('PASS geometry, idempotence, future masking, block selection and matching scores')
if __name__=='__main__':test()
