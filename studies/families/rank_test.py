import jax
import jax.numpy as j
from rank_spec import *
from rank_agent import pick,repair,rank_scores
from prefix_run import load_model
from count_dark_data import static
from count_validity import violations
from valid_agent import score

def test():
    assert ES!=2026123159
    net=load_model(modeldir(159,42)/'FitEvidence.msgpack',out(159)/'registered.md')
    bank=read(modeldir(131,42)/'attempts.npz')['target'][:5]
    draws=static(bank,42,0,eval_seed=ES)
    z=draws['Uniform'][:4,0,:4].copy()
    z[:,:,2:]=z[:,:1,2:]
    z[:,:,:2]=z[:,:1,:2]
    assert not violations(z)[0].any()
    # AllMax first pass vs strongest likelihood vs minimal maximum for each head.
    v=np.array([[[.45,.85],[6,9],[.45,.85]],[[.1,.4],[3,8],[.1,.4]],
                [[.8,.2],[1,4],[.8,.2]],[[.9,.9],[4,1],[.9,.9]]],dtype='f')
    v=np.broadcast_to(v,(4,4,3,2))
    y,idx=pick(j.asarray(z),j.asarray(v),True)
    assert y.shape==(4,3,18)
    np.testing.assert_array_equal(idx,np.tile([[[0,1],[2,3],[1,2]]],(4,1,1)))
    y2,idx2,_=choices(z,v,True)
    np.testing.assert_array_equal(idx,idx2)
    np.testing.assert_array_equal(y,y2)
    x,l=[read(modeldir(131,42)/'attempts.npz')[k][:4].copy() for k in ('x','length')]
    l[:,3:]=0
    orig=jax.jit(score)(net,j.asarray(x),j.asarray(l),j.asarray(z))
    x[:,3:]=999
    ranked=jax.jit(rank_scores)(net,j.asarray(x),j.asarray(l),j.asarray(z))
    np.testing.assert_allclose(ranked,orig[:,:,[0,1,0]],rtol=1e-5,atol=1e-5)
    for u in draws.values():
        assert not violations(u)[0].any()
        t=jax.jit(repair)(j.asarray(u[:2,0]))
        assert not violations(np.asarray(t))[0].any()
    print('PASS independent goal and hazard selection, 3 heads, causal mask, E160 score parity, valid static priors')
if __name__=='__main__':test()
