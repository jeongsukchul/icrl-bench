from e29_play import *
from e29_train import XY

def check():
    net.configure_paper_model()
    p=XY('darkpoint',2,3)
    cfg=p.settings()
    net0=T.initialize(key(42,11),cfg)
    n=8
    x,b,q=map(j.asarray,p.scenarios(ES,11,n,'ID'))
    ((_,_,_,heads),_)=xy_pair(42)
    bank=jax.random.normal(key(ES,40),(n,2,256,2))
    eps=jax.random.normal(key(ES,30),(n,2,3,2))
    w=jax.random.normal(key(ES,20),(n,2,32))
    runs=[]
    for group in ('Raw','Z','Bridge'):
        if group=='Raw':
            m0,_=xy_pair(42);a,settings=net0,cfg
        else:a,settings,m0,_=load(group,42)
        fn=compiler(p,settings,n,group)
        spec=jax.eval_shape(fn,a,m0,x,b,q,eps,w,bank,j.array(0))
        assert spec[-1].shape==(6,n,32 if group=='Z' else 2)
        note('ok',group)
    gate=j.array([1,0,0,0,1,0,1,0],bool)
    cond=jax.random.normal(key(ES,51),(n,72))
    pred=gaussian_moment(heads[1],cond,bank[:,0],w[:,0,:2],gate)
    ref=samples(dict(head=heads[1]),'fm',cond,bank[:,0],16)
    ref=np.asarray(ref,dtype=float)
    np.testing.assert_array_equal(pred[~gate],0)
    for i in np.flatnonzero(gate):
        actual=ref[i].mean(0)+np.linalg.cholesky(np.cov(ref[i].T)+1e-8*np.eye(2))@np.asarray(w[i,0,:2])
        np.testing.assert_allclose(pred[i],actual,rtol=1.e-4,atol=1.e-5)
    note('moment checks passed')
if __name__=='__main__':check()
