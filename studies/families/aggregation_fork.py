"""Rescore E153 failure histories without changing any candidate or replacement."""
import sys
from aggregation_model import *

def run(s):
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    guard(154)
    net,codes,x,l=get_data(s)
    pool=train(s,net,codes,x,l)
    bank=codes[np.arange(len(codes))%128<112]
    for sid,sp in enumerate(SPLITS):
        guard(154)
        path=raw(154,s,'Fork',sp)
        if path.with_suffix('.sha').exists():
            assert read(path)['protocol']==digest(PLAN)
            continue
        d=histories(s,sp)
        f=original(s,sp)
        assert np.array_equal(f['sources'],d['sources'])
        lane,k=f['lane'],f['k']-1
        packs=[]
        for block,a in enumerate(range(0,len(k),256)):
            ind=np.minimum(a+np.arange(256),len(k)-1)
            ix=lane[ind]
            X,L=d['tokens'][ix].copy(),d['length'][ix].astype('i')
            future=np.arange(20)>=k[ind,None]
            X[future]=0
            L[future]=0
            assert not X[..., -1].any()
            draws=bank[np.random.default_rng([2026124153,s,sid,block]).integers(len(bank),size=(256,32))]
            z=np.concatenate([draws,*(f[h+'proposal'][ind] for h in HEADS)],1)
            u=np.asarray(score(net,pool,X,L,z))
            assert np.isfinite(u).all()
            # Separate true-code probe. Never part of the empirical likelihood reference.
            ref=np.concatenate([draws,d['world'][ix,None,:2]],1)
            truth=np.asarray(score(net,pool,X,L,ref))[:,-1]
            trial=u[:,32:,: ,0]+.5
            stored=np.concatenate([f[h+'score'][ind] for h in HEADS],1)
            np.testing.assert_allclose(trial,stored,atol=2e-5)
            np.testing.assert_array_equal(trial>.5,stored>.5)
            packs.append((u[:,32:][:len(k)-a],truth[:len(k)-a]))
        risk,truth=map(np.concatenate,zip(*packs))
        save(path,risk=risk,truth=truth,lane=lane,k=k+1,seed=s,split=sp,protocol=digest(PLAN),
             source=digest(raw(153,s,'Fork',sp)),weights=digest(modeldir(154,s)/'FitPool.msgpack'))
        note(154,s,sp,len(k),'verified')
if __name__=='__main__':run(int(sys.argv[1]))
