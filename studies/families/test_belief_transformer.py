"""CPU checks for history-only generation. No simulator or run files."""
import jax
import jax.numpy as j
import numpy as np
from belief_transformer import HistoryTransformer


def test_transformer():
    key=jax.random.PRNGKey(172)
    x=jax.random.normal(key,(3,101,64))
    mask=j.array([[False]*101,[True]*101,[False]*19+[True]+[False]*71+[True]*10])
    y=x[:,0]
    for kind in ('FM','Gaussian'):
        m=HistoryTransformer(kind)
        w=m.init(key,x,mask,y,key)
        grad=jax.jit(jax.grad(m.apply))(w,x,mask,y,key)
        assert all(np.isfinite(a).all() for a in jax.tree.leaves(grad))
        for layer in ('reader_0','reader_1','history_layers_0','history_layers_1'):
            assert sum(float(j.linalg.norm(a)) for a in jax.tree.leaves(grad['params'][layer]))>0
        h,_=m.apply(w,x,mask,method=m.encode)
        g,_=m.apply(w,x.at[:,70:].add(10),mask,method=m.encode)
        np.testing.assert_allclose(h[:,:71],g[:,:71],atol=1e-5)
        f=jax.jit(lambda v:m.apply(w,v,mask,key,2,method=m.draw))
        z=f(x)
        assert z.shape==(3,2,64) and np.isfinite(z).all()
        np.testing.assert_allclose(f(j.where(mask[...,None],x,999.)),z,atol=1e-6)
        assert not np.allclose(f(x[:,::-1])[1],z[1])
        if kind=='FM':
            memory=m.apply(w,x,mask,method=m.memory)
            ref=jax.random.normal(key,(2,3,64)).swapaxes(0,1)
            for i in range(16):
                ref+=m.apply(w,memory,ref,j.full((3,2,1),i/16.),method=m.read)/16.
            np.testing.assert_allclose(z,ref,atol=1e-5)
        print(kind,'passed',sum(a.size for a in jax.tree.leaves(w)))


if __name__=='__main__':
    test_transformer()
