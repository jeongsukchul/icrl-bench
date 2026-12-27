"""Two lanes with identical prefixes must hide the different future goals."""
from reacher5 import Game5, ES, SEEDS, SPLITS
import numpy as np
def test_hidden():
    from prefix_physics import reach
    g=Game5(SEEDS[0])
    assert g.d==10 and g.h==300 and g.k==3
    worlds=[g.env[sp] for sp in ('train',*SPLITS)]
    sequences=np.concatenate([w.task.reshape(-1,10) for w in worlds])
    assert len(np.unique(sequences,axis=0))==1024
    assert len({ES+offset+i for offset in (0,23) for i in (0,10000,20000)})==6
    w=worlds[0]
    w.starts[1]=w.starts[0]
    w.task[1,0]=w.task[0,0]
    it=reach(w,np.arange(2),0,g.h)
    for t in range(g.h):
        q,a=next(it)
        np.testing.assert_array_equal(q[0],q[1])
        if q[0,5]>0 and np.any(a[0]!=a[1]):break
        np.testing.assert_array_equal(a[0],a[1])
        reward,_,_=it.send(a)
        np.testing.assert_array_equal(reward[0],reward[1])
    assert q[0,5]>0 and np.any(a[0]!=a[1])
    it.close()
    print('distinct splits, identical public prefix with different future goals, t=',t)
if __name__=='__main__':test_hidden()

def test_paired():
    from prefix_physics import reach
    w=Game5(SEEDS[0]).env['train']
    w.starts[1::2]=w.starts[::2]
    w.task[1::2,0]=w.task[::2,0]
    it=reach(w,np.arange(512),0,300)
    active=np.ones(256,dtype=bool)
    for t in range(300):
        q,a=next(it)
        np.testing.assert_array_equal(q[::2][active],q[1::2][active])
        arrived=q[::2,5]>0
        active&=~arrived
        if not active.any():break
        np.testing.assert_array_equal(a[::2][active],a[1::2][active])
        r,_,_=it.send(a)
        np.testing.assert_array_equal(r[::2][active],r[1::2][active])
    it.close()
    print('training pairs with identical public inputs up to first hit or horizon:',len(active),'reached:',sum(~active))
if __name__=='__main__':test_paired()
