from outcome_memory import *
import numpy as np

def test_fields():
    x=j.zeros((2,K,H,14)).at[:,0,2,-1].set(1).at[:,1,1,-3].set(1)
    z=j.arange(2*K*8,dtype=j.float32).reshape(2,K,8)
    length=j.full((2,K),3)
    key=jax.random.PRNGKey(20)
    def get(m,x=x,z=z):
        return fields(x,z,length,j.array([2,1]),ARMS.index(m),key,81)[0]
    f=get('F')
    np.testing.assert_allclose(f[0,:3,-5],[.9801,.99,1],rtol=1e-5)
    np.testing.assert_allclose(f[0,H:H+3,-4],[.99,1,0])
    np.testing.assert_equal(np.array(f[1,H:]),0)
    np.testing.assert_equal(np.asarray(get('M')[...,14:]),0)
    np.testing.assert_equal(np.asarray(get('D')[...,14:22]),0)
    np.testing.assert_equal(np.asarray(get('C')[...,-5:]),0)
    np.testing.assert_equal(np.asarray(get('E')[0,:3,-5]),1)
    for m in ARMS:
        np.testing.assert_array_equal(get(m),get(m,x.at[:,2:].set(999),z.at[:,2:].set(999)))
    r=np.asarray(shuffle_pairs(z,j.array([2,0]),j.array([8,1]),key))
    for a,b in ((0,3),(3,8)):
        assert set(r[0,a:b,0])==set(np.asarray(z)[0,a:b,0])
        assert (r[0,a:b,0]!=np.asarray(z)[0,a:b,0]).all()
    np.testing.assert_array_equal(r[1],np.asarray(z)[1])
    mod=Adapter()
    np.testing.assert_equal(np.array(mod.apply(mod.init(key,f),f)),0.)
    print('memory fields, padding, no look-ahead, shuffle, zero init OK')
if __name__=='__main__':test_fields()
