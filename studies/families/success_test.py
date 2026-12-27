from success_fork import *
def fork_test():
    for i in FORK:
        guard(i)
        e=BASE[i]
        from types import SimpleNamespace
        g=SimpleNamespace(e=80 if e==178 else 81,d=18 if e==178 else 4,a=2,k=20,h=75)
        def policy(m):return load_model(modeldir(e,42)/(m+'.msgpack'),plan_for(e))
        a=Fork(g,'Gaussian')
        p=(policy('ASTEROID'),policy('Gaussian'))
        # Staggered successes with an invalid hit in row 3.
        st=a.init(3)
        w=p[0]['polmem']['params']['Dense_1']['kernel'].shape[0]
        qdim=27 if e==178 else 7
        q=j.zeros((3,qdim))
        st=a.update(p,st,j.int32(0),j.ones((3,w)),j.array([1,1,0],bool),j.array([1,0,1],bool),None)
        x,branch=a.act(p,st,q,jax.random.PRNGKey(0),j.int32(1),0)
        np.testing.assert_array_equal(branch[:,0],[1,0,0])
        for r,net in enumerate((a.donor,a.student)):
            ref,_=net.act(p[r],st[r],q,jax.random.PRNGKey(0),j.int32(1),0)
            np.testing.assert_allclose(x[np.array([1,2] if r==0 else [0])],ref[np.array([1,2] if r==0 else [0])],atol=2e-6)
        print('fork check passed',i)
    for i in FORK:write(out(i)/'tested',test='fork-public-v1')
if __name__=='__main__':fork_test()
