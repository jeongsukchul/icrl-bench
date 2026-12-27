"""Replay synthetic public prefixes on CPU, including a reset and padding."""
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as j
from dynamics_model import Ranker,Code,Basis,scores
from dynamics_study import PLAN,modeldir,training
from prefix_run import load_model

def test_prefixes():
    for i,s,src,env,dim,actions,qdim,k,h in [(252,42,191,82,64,6,57,20,243),(253,52,209,177,69,40,41,10,20)]:
        net=Ranker(SimpleNamespace(e=env,d=dim,a=actions,k=k,h=h))
        m=load_model(modeldir(i,s)/'Dynamics.msgpack',PLAN)
        p=load_model(modeldir(src,s)/'FM.msgpack',training(src))
        dyn=m['0'],m['1']
        par=p,dyn,j.int32(1)
        st=net.init(2)
        rng=np.random.default_rng(i)
        @jax.jit
        def step(state,q,key,end,valid):
            a,g=net.act(par,state,q,key,0,0)
            x=j.concatenate((q,jax.nn.one_hot(a,actions),end[:,None],j.zeros((2,1))),1)
            return net.update(par,state,0,x,valid,end,g),x,g
        total=[];last=None
        for t in range(6):
            q=j.asarray(rng.normal(size=(2,qdim)),dtype='f')
            if env==177:q=q.at[:,4:39].set(0.)
            end=j.asarray([t==1,t==2]);valid=j.asarray([t!=2,True])
            key=jax.random.PRNGKey(t)
            nextstate,x,g=step(st,q,key,end,valid)
            if last is not None:
                xx,use=last
                total.append((Basis(net.dim).apply(m['0'],xx),q[:,:net.dim]-xx[:,:net.dim],use))
            z=j.asarray(rng.normal(size=(2,8,dim)),dtype='f')
            v=Code().apply(m['1'],z)
            ref=j.zeros((2,8))
            for b,y,u in total:
                ref+=j.square(j.einsum('bdi,bni->bnd',b,v)-y[:,None]).sum(-1)*u[:,None]
            actual=scores(g,v)
            np.testing.assert_allclose(actual,ref,rtol=3e-5,atol=2e-5)
            np.testing.assert_array_equal(actual.argmin(-1),ref.argmin(-1))
            if t==0:np.testing.assert_array_equal(actual,0)
            last=(x[:,:-2],valid & ~end)
            st=nextstate
        print(i,'streaming score and chosen index matched explicit replay, including reset and padding')
if __name__=='__main__':test_prefixes()
