"""Read the frozen Transformer on complete causal histories, decode with paired noise."""
import json,sys
import numpy as np
import jax
import jax.numpy as j
from common import ROOT,write,note
from e30_train import folder,sha,net,restored
from e33_queries import D,ES,SPLITS
from icrl_bench.context.estimators.native_direct_z import samples

def extract(s):
    assert jax.default_backend()=='gpu' and s in (42,43,44)
    net.configure_paper_model()
    info=dict(seed=s)
    models={}
    for method,tag in [('gaussian','G'),('fm','F')]:
        directory=folder(s)/'models'/method
        fit=json.loads((directory/'fit.json').read_text())
        path=directory/'model.msgpack'
        assert sha(path)==fit['sha256']
        info[tag+'_sha']=fit['sha256']
        models[tag]=restored(path)
    @jax.jit
    def encode(model,frames,idx):
        h=net.sequence(model['params']['encoder'],model['spectral'],model['stats']['norm'],
                       frames,attention='xla_block256',rematerialize=False)
        return h[j.arange(len(frames))[:,None],idx]
    def drawer(method):
        @jax.jit
        def draw(model,cond,u):
            y=samples(model['params'],method,cond,u,16)
            return 1.5*j.clip(model['stats']['z_mean']+y*model['stats']['z_std'],-1.,1.)
        return draw
    drawers={'G':drawer('gaussian'),'F':drawer('fm')}
    for stream,split in enumerate(SPLITS):
        if split=='archive':
            with np.load(ROOT/f'models/E32/E32-{s}-features.npz') as old:
                for tag in models:
                    assert str(old[tag+'_sha'])==info[tag+'_sha']
                    info[split+'_'+tag+'_h']=old[tag+'_h'][old['test']]
                e=old['e'][old['test']]
        else:
            with np.load(D/(split+'.npz')) as pack:
                f,st,e=[pack[k] for k in ('frames','first','evidence')]
        n=len(e)
        if stream>=3:
            noise=np.random.default_rng([ES,35,stream]).standard_normal((n//2,20,128,18),dtype=np.float32)
            noise=np.repeat(noise,2,axis=0)
        for tag,model in models.items():
            pref=split+'_'+tag
            if split!='archive':
                h=np.concatenate([np.asarray(encode(model,f[i:i+8],st[i:i+8])) for i in range(0,n,8)])
                assert h.shape==(n,20,64) and np.isfinite(h).all()
                np.testing.assert_allclose(h[::2,0],h[1::2,0],atol=1e-5)
                if stream==3:
                    alt=f[:8].copy()
                    alt[np.arange(1500)[None,:]>st[:8,9:10]]=0.
                    np.testing.assert_allclose(np.asarray(encode(model,alt,st[:8]))[:,:10],h[:8,:10],atol=1e-5)
                info[pref+'_h']=h
            if stream>=3:
                cond=np.concatenate([info[pref+'_h'],e],axis=-1)
                maps=np.concatenate([np.asarray(drawers[tag](model,cond[i:i+2],noise[i:i+2])) for i in range(0,n,2)])
                assert np.isfinite(maps).all()
                if split!='archive':np.testing.assert_allclose(maps[::2,0],maps[1::2,0],atol=1e-5)
                info[pref+'_maps']=maps.reshape(n,20,128,9,2)
            note(s,pref,'verified')
    write(D/f'features-{s}.npz',**info)
if __name__=='__main__':extract(int(sys.argv[1]))
