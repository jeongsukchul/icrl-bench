from prefix_run import batch_at
from prefix_model import Agent,Memory,append,encode
from prefix_world import key
import jax
import jax.numpy as j
import numpy as np

def check():
    x=jax.random.normal(key(45,2),(2,8,7))
    m=Memory().init(key(43,1),x)
    q=j.ones((2,8,5))
    dims=(x,q,q,j.ones((2,3)),j.zeros(2),j.full(2,8))
    rows=j.arange(2)
    for kind in ['DPT','FM1','Gaussian8','HT','Point']:
        agent=Agent(kind,3,2,True,8)
        state=agent.init(2)
        z=j.zeros((2,0,1) if agent.est is None else (2,agent.count,20 if kind=='HT' else 3))
        p=dict(polmem=m,policy=agent.policy.init(key(3,1),state[0][:,:,:32],j.zeros((2,8),bool),q[:,0],z))
        if agent.est:
            p.update(estmem=m,est=agent.est.init(key(3,3),encode(m,x),j.ones((2,8),bool),key(2,4),target=dims[3],x=x))
        for i in [0,1,5]:
            hist,mask,*_=batch_at(dims,rows,j.full(2,i),8)
            np.testing.assert_array_equal(mask.sum(1),i)
            xx=x.at[:,i:].set(1000)
            np.testing.assert_array_equal(batch_at((xx,*dims[1:]),rows,j.full(2,i),8)[0],hist)
        def pred(xx,L):
            ag=Agent(kind,3,2,True,L)
            st=ag.init(2)
            for t in range(6):
                st=ag.update(p,st,0,xx[:,t],j.ones(2,bool),j.zeros(2,bool),(st[3],st[4]))
            return ag.act(p,st,q[:,0],key(8,1),1,0)[0]
        changed=x.at[:,0].add(4)
        np.testing.assert_allclose(pred(x,3),pred(changed,3),atol=1e-6)
        assert float(j.max(abs(pred(x,8)-pred(changed,8))))>1e-6
        np.testing.assert_allclose(pred(x,8),pred(x.at[:,6:].add(4),8),atol=1e-6)
        print('PASS',kind)
if __name__=='__main__':check()
