"""CPU-only check of the trained head interface, causal attention and online cache."""
from e49_eval import net, restored, jax, j, np, samples, model, ARMS, ARCHIVE

def check():
    net.configure_paper_model()
    with np.load(ARCHIVE) as data:
        seq=j.asarray(data['frames'][:2,:16])
    for kind in ARMS:
        item=restored(model(42,kind)/'model.msgpack')
        params=item['params']
        args=(params['encoder'],item['spectral'],item['stats']['norm'])
        state=net.sequence(*args,seq,attention='xla')
        changed=net.sequence(*args,seq.at[:,8:].set(1.5),attention='xla')
        np.testing.assert_allclose(state[:,:8],changed[:,:8],atol=1e-5)
        def step(cache,t):
            y,new=net.cached_sequence(*args,seq[:,t],cache,t)
            return new,y
        _,online=jax.lax.scan(step,net.init_cache(2,17),j.arange(16))
        diff=float(j.max(j.abs(state-online.swapaxes(0,1))))
        assert diff<.001,diff
        draw=samples(params,'nominal' if kind=='rma' else kind,online[-1],j.zeros((2,1,32)),16)
        assert draw.shape==(2,1,32) and j.isfinite(draw).all()
        print(kind,seq.shape,state.shape,draw.shape,'causal and cache checks passed',diff)
if __name__=='__main__':check()
