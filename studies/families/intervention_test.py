"""Preflight with train-only public prefixes. No policy updates."""
from intervention_noise import *
from intervention_run import game

def test():
    s=42
    g=game(177,s)
    with np.load(modeldir(177,s)/'stage9.npz') as f:
        x=f['0'][:8]
        q=f['1'][np.arange(8)*20]
    for kind in ('Gaussian','FM'):
        est=load_model(modeldir(195,s)/(kind+'.msgpack'),plan_for(195))
        ag=Probe(g,kind,'Sample',evaluation_seed(177))
        data=bank(196,s,g,est,ag)
        assert data['bank'].shape==(10,64,20,4,32)
        params=dict(est,**data,lo=-j.ones(g.d),hi=j.ones(g.d),fixed=ag.block(1,8))
        mem=encode(est['polmem'],j.asarray(x))
        st=(mem,j.full(8,180,dtype=j.int32))
        inputs=st,j.asarray(q),key(1,0),j.int32(9),0
        base=Matched(g,kind).act(est,*inputs)[0]
        for mode in ('Sample',*MODES):
            ag.mode=mode
            a,diag=ag.act(params,*inputs)
            assert np.isfinite(diag).all()
            if mode in ('Sample','Fixed'):
                np.testing.assert_array_equal(a,base)
                np.testing.assert_allclose(diag[:,2],0,atol=1e-8)
            if mode=='Shuffle':assert np.asarray(diag[:,2]).mean()>0
        print(kind,'OK',flush=True)
    for i in P0:
        guard(i)
        write(out(i)/'tested',paired_noise=True)
if __name__=='__main__':test()
