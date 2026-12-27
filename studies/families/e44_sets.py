"""Post-review Alchemy token-set intervention, keeping the chosen actor fixed."""
from e44_finite import *
sys.path.insert(0,str(R/'alchemy_p9_1216'))
from student import net,read
for seed in (42,43,44):
    d=np.load(OUT/f'E44-Alchemy-{seed}.npz')
    ctrl=jax.tree.map(lambda a:a[2],read(R/f'alchemy_p9_1216/out/{seed}/ppo200.msgpack'))
    z,p=d['z'],d['p']
    multi=np.flatnonzero((p>0).sum(1)>1)
    # Shift each public belief among same-cardinality cases, when possible.
    ix=np.arange(len(p))
    count=(p>0).sum(1)
    for k in np.unique(count):ix[count==k]=np.roll(ix[count==k],1)
    valid=(ix!=np.arange(len(ix)))&(count>1)
    @jax.jit
    def f(h):
        z=h.reshape(-1,16,32)
        obs=j.tile(j.eye(4)[0],(len(z),1))
        return jax.nn.softmax(net.apply(ctrl,obs,z,j.ones(z.shape[:2],bool))[0]).reshape(len(p),8,6)
    exact=np.random.default_rng(BASE).random((len(p),128))
    u=(exact[...,None]>=p.cumsum(-1)[:,None]).sum(2).clip(0,47)
    arrays={}
    for m,y in [('fm',d['fm'][:,:128]),('gaussian',d['gaussian'][:,:128]),('exact',z[u])]:
        probs=np.array(f(y))
        if m!='exact':np.testing.assert_allclose(probs,d[m+'_a'],atol=1e-5)
        pred=probs.argmax(-1)
        arrays[m]=np.stack([(pred!=pred[ix]).mean(-1),
                            (pred[:,::2]!=pred[:,1::2]).mean(-1),
                            (pred!=d['mean_a'][0].argmax(-1)[:,None]).mean(-1)],1)
        print(seed,m,arrays[m][valid].mean(0))
    dump('Sets',seed,valid=valid,**arrays)
