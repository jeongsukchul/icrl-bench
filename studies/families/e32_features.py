"""Extract causal readouts at exactly the episode refresh points, without updates."""
import json,sys
import numpy as np
import jax
import jax.numpy as j
from common import ROOT,write,note
from e30_train import dataset,folder,sha,net,restored
from e32_queries import ES,queries
from icrl_bench.context.estimators.native_direct_z import samples


def extract(s):
    assert s in (42,43,44) and jax.default_backend()=='gpu'
    net.configure_paper_model()
    d,parts,receipt=dataset()
    x=d['frames']
    ref=json.loads((ROOT/f'models/E31-{s}/probe.json').read_text())
    test=parts['test']
    np.testing.assert_array_equal(test,ref['test'])
    # All 20 online decision points, including the empty-history control.
    first,qs=queries(d)
    ix=np.arange(len(x))[:,None],first
    e=d['evidence'][ix]
    for j0,col in [(27,0),(28,4)]:
        np.testing.assert_array_equal(e[:,:,col]>0,np.cumsum(x[:,:,j0],axis=1)[ix]>0)
    noise=np.random.default_rng([ES,7]).standard_normal((len(test),20,128,18)).astype('f')
    info=dict(e=e,first=first,seed=s,**parts)
    for name,(q,points) in qs.items():
        info[name+'_q']=q
        info[name+'_xy']=points
        note(s,name,len(q),'pairs')
    @jax.jit
    def encode(model,frames,idx):
        h=net.sequence(model['params']['encoder'],model['spectral'],model['stats']['norm'],
                       frames,attention='xla_block256',rematerialize=False)
        return h[j.arange(len(frames))[:,None],idx]
    for method,tag in [('gaussian','G'),('fm','F')]:
        directory=folder(s)/'models'/method
        fit=json.loads((directory/'fit.json').read_text())
        path=directory/'model.msgpack'
        assert sha(path)==fit['sha256']==ref['results'][tag+'Base']['sha256']
        assert fit['archive_sha256']==receipt['sha256'] and fit['teacher_sha256']==receipt['raw_context_sha256']
        model=restored(path)
        features=[]
        for start in range(0,len(x),8):
            ids=np.minimum(np.arange(start,start+8),len(x)-1)
            h=np.asarray(encode(model,x[ids],first[ids]))
            if not start:
                alt=x[ids].copy()
                alt[np.arange(1500)[None,:]>first[ids,8:9]]=0
                np.testing.assert_allclose(np.asarray(encode(model,alt,first[ids]))[:,:9],h[:,:9],atol=1e-5)
            features.append(h)
        h=np.concatenate(features)[:len(x)]
        assert h.shape==(812,20,64) and np.isfinite(h).all()
        @jax.jit
        def draw(model,cond,u):
            y=samples(model['params'],method,cond,u,16)
            return 1.5*j.clip(model['stats']['z_mean']+y*model['stats']['z_std'],-1.,1.)
        cond=np.concatenate([h[test],e[test]],axis=-1)
        maps=np.concatenate([np.asarray(draw(model,cond[i:i+2],noise[i:i+2])) for i in range(0,len(test),2)])
        assert maps.shape==(82,20,128,18) and np.isfinite(maps).all()
        info[tag+'_maps']=maps.reshape(82,20,128,9,2)
        info[tag+'_h']=h
        info[tag+'_sha']=fit['sha256']
        note(s,method,'verified frozen')
    write(ROOT/f'tmp/E32-{s}-features.npz',**info)
if __name__=='__main__':extract(int(sys.argv[1]))
