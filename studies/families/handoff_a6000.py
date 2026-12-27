"""A6000 port of the registered E233 replay. Single method per GPU."""
from seed_handoff import *

def run():
    guard()
    from suite_run import Replay, make, load_model
    import jax
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'A6000' in jax.devices()[0].device_kind
    weights=json.loads((out(214)/'weights.json').read_text())
    g=make(179,42)
    assert sys.argv[1] in M
    for m in (sys.argv[1],):
        roll=g.make_roll(Replay(g,m),False)
        for t in SEEDS:
            path=modeldir(179,t)/(m+'.msgpack')
            assert digest(path)==weights[f'{t}/{m}']
            params=load_model(path,training(179))
            pairs=([(42,'ID')] if t==42 else [])+[(s,sp) for s,sp in product(SEEDS,SPLITS) if s!=t]
            for s,sp in pairs:
                guard()
                marker=D/('identity-'+m+'.json')
                dst=dest(s,m,m,t,sp)
                if (marker if s==t else dst).exists():continue
                tic=time.monotonic()
                ref=reference(s,m,m,sp)
                for k in G:np.testing.assert_array_equal(ref[k],g.sets[sp][k])
                mask=ref['common']
                assert not ref['actions'][~mask].any()
                a=ref['actions'].reshape(256,1500,2)
                pieces=[]
                for u in (0,128):
                    ix=np.arange(u,u+128)
                    pieces.append(roll((params,a[ix]),sp,ix,20,0,ES+u))
                r,c,y,l,tape,tokens=tuple(map(np.concatenate,zip(*pieces)))
                assert np.isfinite(tape).all() and np.isfinite(tokens).all()
                np.testing.assert_array_equal(tape[mask],ref['actions'][mask])
                tokens[~mask]=0
                np.testing.assert_array_equal(stamp(tokens),ref['stamp'])
                np.testing.assert_array_equal(prefix(y),mask)
                data=dict(reward=r,cost=c,success=y,length=l)
                for k,v in data.items():
                    select=slice(None) if s==t else mask
                    np.testing.assert_array_equal(v[select],ref[k][select])
                if s==t:
                    write(marker,method=m,protocol=guard(),seed=s,split=sp,source=digest(cell(214,s,m,m,sp)))
                    log(f'E233 {m} seed 42 ID 256 maps · all-episode replay of the same model matches')
                else:
                    save(s,m,m,t,sp,ref,data)
                    n=len(list((ROOT/'raw').glob('E233-*Plus*.npz')))
                    log(f'E233 {n}/36 · {m} {s}→{t} {sp} · shared history matches · {time.monotonic()-tic:.1f}s')

if __name__=="__main__":run()
