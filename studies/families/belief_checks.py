"""CPU checks for public inputs, sample tokens, and per-task accounting."""
import numpy as np
import jax
import jax.numpy as j
from belief_games import Room,Alchemy
from belief_net import Student
from belief_transfer import Transfer,empty,add,read
from belief_specs import SPECS,SEEDS,methods,FITS

def test():
    key=jax.random.PRNGKey(42)
    g=Room('E55',42)
    pos=j.array([[4,2],[5,1]])
    token=g.transition(pos,j.array([4,4]),pos,j.array([True,False]))[:,None]
    valid=j.ones((2,1),bool)
    z=g.exact(token,valid,key)
    cells=np.rint((np.asarray(z)+1)*4.5).astype(int)
    assert (cells[0]==[4,2]).all() and not (cells[1]==[5,1]).all(-1).any()
    a=Alchemy('E58',42)
    rule=j.zeros((1,18),j.int32)
    axis=j.repeat(j.arange(3),6)[None]
    action=j.tile(j.arange(6),3)[None]
    history=a.transition(axis,action,rule)
    z=a.exact(history,j.ones_like(rule,bool),key)
    assert (z==a.rules[0]).all()
    actor=Student(6,False)
    q=j.ones((1,3))
    mask=j.arange(18)[None]>=6
    z=jax.random.normal(key,(1,8,9))
    w=actor.init(key,history,mask,q,z)
    u=actor.apply(w,history,mask,q,z)
    v=actor.apply(w,history.at[:,:6].set(-7),mask,q,z[:,::-1])
    np.testing.assert_allclose(u,v,atol=1e-5)
    # An online prefix must exactly match the archive. Include variable-length episodes.
    game=Transfer('E61',42)
    game.k=3
    game.l=4
    ep=np.array([[0,0,0,1,1,2,2,2,2]])
    x=np.stack([np.arange(9),np.array([0,2,2,0,1,2,2,4,0])],-1)[None].astype('f')
    batch=game.prepare(x,x[:,:,:1],j.ones((1,2)),x[:,:,0],np.ones(ep.shape,bool),ep,[0],[0])
    h,valid,q,_,y=batch(key)
    mem=empty(1,4,3,2)
    for i in range(9):
        rows=np.asarray(y)==i
        assert rows.any()
        actual,m=read(mem)
        assert np.array_equal(h[rows],np.repeat(actual,rows.sum(),0))
        assert np.array_equal(valid[rows],np.repeat(m,rows.sum(),0))
        mem=add(mem,j.asarray(x[:,i]),j.asarray([i in (2,4,8)]),j.ones(1,bool))
    print('controls passed. students, estimators',sum(len(methods(e))*len(SEEDS) for e in SPECS),len(SPECS)*len(FITS)*len(SEEDS))
if __name__=='__main__':test()
