import numpy as np
from transfer_outcome_agent import *

def test_reuse():
    x=j.zeros((1,4,2,13)).at[0,0,0,-4:-2].set(j.array([.2,-.1])).at[0,0,0,-1].set(1)
    x=x.at[0,1,0,-1].set(1)
    z=j.zeros((1,4,4))
    v=j.ones((1,8),bool)
    np.testing.assert_allclose(reuse(84,x,z,v,j.zeros((1,2)),1),[[.2,-.1]])
    data=np.load(ROOT.parent/'alchemy_p9_1216/control.npz')
    axes=np.tile(np.arange(3),(48,1))
    actions=data['r'].argmax(-1)
    x=j.zeros((48,3,1,21)).at[:,:,0,:3].set(jax.nn.one_hot(axes,3))
    x=x.at[:,:,0,5:11].set(jax.nn.one_hot(actions,6)).at[:,:,:, -1].set(1)
    mask=j.ones((48,3),bool)
    raw=j.zeros((48,9))
    np.testing.assert_array_equal(reuse(90,x,None,mask,raw,9),data['physics'])
    assert (np.abs(reuse(90,x,None,mask,raw,1)).sum(1)==1).all()
    assert not reuse(90,x,None,~mask,raw,1).any()
    x=j.zeros((1,3,2,19)).at[0,0,1,5].set(.33333).at[0,0,1,8].set(.4)
    x=x.at[0,1,0,5].set(.66666).at[0,1,0,10].set(-.3)
    np.testing.assert_allclose(reuse(86,x,None,j.ones((1,6),bool),j.zeros((1,6)),9),[[.4,0,-.3,0,0,0]])
    x=x.at[0,0,1,-1].set(.1)
    pair=j.ones((1,3,4))
    for m in range(len(ARMS)):
        def build(x,p):
            return inputs(x,p,j.array([[2,2,2]]),j.array([2]),m,jax.random.PRNGKey(0),86)[0]
        np.testing.assert_array_equal(build(x,pair),build(x.at[:,2:].set(1.),pair.at[:,2:].set(99.)))
    assert (reuse(82,x,pair,j.ones((1,6),bool),j.zeros((1,2)),9)==1).all()
    assert (reuse(82,x,pair,j.ones((1,6),bool),j.zeros((1,2)),1)==0).all()

def test_previous_episode_only():
    # Two completed attempts. The first has padded rewards, the last is in the future.
    x=j.zeros((1,3,3,2)).at[0,:,:,1].set(j.array([[1.,2.,30.],[3.,4.,5.],[6.,7.,8.]]))
    codes=j.arange(6).reshape(1,3,2)
    def packed(arm):
        f,mask=inputs(x,codes,j.array([[2,3,3]]),j.array([2]),ARMS.index(arm),jax.random.PRNGKey(4),82)
        np.testing.assert_array_equal(mask[0],[1,1,0,1,1,1,0,0,0])
        assert not np.asarray(f[~mask]).any()
        return np.asarray(f[mask])
    e=packed('E')
    np.testing.assert_allclose(e[:,-1],[3,3,12,12,12])
    np.testing.assert_allclose(packed('F')[:,-1],[2.98,2.,3+4*.99+5*.99**2,8.95,5.],rtol=1.e-6)
    for arm in ('G','P'):
        t=packed(arm)
        np.testing.assert_array_equal(t[:,-1],e[:,-1])
        np.testing.assert_array_equal(t[:,2:4],[[2,3],[2,3],[0,1],[0,1],[0,1]])
    assert not packed('M')[:,2:].any()
    assert not packed('D')[:,2:4].any()
    assert not packed('C')[:,-1].any()

if __name__=='__main__':
    test_reuse()
    test_previous_episode_only()
    print('OK')
