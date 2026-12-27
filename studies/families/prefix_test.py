import numpy as np
import jax, jax.numpy as j
from prefix_world import Game,key
from prefix_model import Agent,Memory,encode,append

def check(e):
    g=Game(e,42)
    if e in (80,89):
        from prefix_run import archive
        x,q,y,z,lo,hi=archive(g)
        data=x[:2],q[:2],y[:2],np.arange(x.shape[1])<hi[:2,None]
    else:data=g.make_roll(None,True,True)(None,"train",np.arange(2),g.k,0,113)
    x,q,y,v=data
    print(e,x.shape,q.shape,y.shape,v.sum(),g.target().shape)
    ag=Agent('DPT',g.d,g.a,e in [80,81,86,87,89],g.l)
    p={'polmem':Memory().init(key(2,1),j.asarray(x[:,:1]))}
    mem=ag.init(2)
    p['policy']=ag.policy.init(key(2,2),mem[0],j.zeros(mem[0].shape[:2],bool),j.asarray(q[:,0]),j.zeros((2,0,1)))
    res=g.make_roll(ag,True)(p,'train',np.arange(2),2,0,114)
    assert not res[-1][:,2*g.h:].any()
    result=g.make_roll(ag,False)(p,'ID',np.arange(2),g.k,0,222)
    print(e,result[-1][0,:3])
if __name__=='__main__':
    import sys
    for e in sys.argv[1:]:check(int(e))
