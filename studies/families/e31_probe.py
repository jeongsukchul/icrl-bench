"""Frozen history diagnostics, with the same post-hoc ridge readout on all six arms."""
import jax
import jax.numpy as jnp
import numpy as np

from common import ROOT,note,write
from e31_train import dataset,targets,home,read,restored,sha,net
from e31_play import play

def probe(s):
    net.configure_paper_model()
    data,parts,receipt=dataset()
    y,meta=targets(s,data,parts,receipt)
    assert read(home(s)/'labels.json')['alignment']==meta
    train=parts['train'][:128]
    test=parts['test']
    ids=np.concatenate([train,test])
    lengths=data['valid'][ids].sum(1)
    assert len(test)==82 and lengths.min()>4
    # The last usable frame has index length - 1.
    pct=np.array([25,50,75,100])
    pos=np.floor((lengths[:,None]-1)*pct/100).astype('int32')
    assert data['valid'][ids[:,None],pos].all()
    @jax.jit
    def encode(enc,spec,norm,x,k):
        h=net.sequence(enc,spec,norm,x,attention='xla_block256',rematerialize=False)
        return h[jnp.arange(len(x))[:,None],k]
    def unit(t):
        return t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
    def measure(h):
        h=h.astype(float)
        h-=h[:len(train)].mean(0)
        x,v=np.split(h,[len(train)])
        mean=y[train].astype(float).mean(0)
        w=np.linalg.solve(x.T@x+np.eye(x.shape[-1]),x.T@(y[train]-mean))
        score=unit(v@w+mean)@unit(y[test].astype(float)).T
        assert np.isfinite(score).all()
        return dict(cosine=float(np.trace(score)/len(test)),
                    top1_pct=float(100*np.mean(score.argmax(1)==np.arange(len(test)))))
    result={}
    for label,d in [('Base',ROOT/f'models/E30-{s}'),('Align',home(s)/'cosine'),('NCE',home(s)/'infonce')]:
        for prefix,method in [('G','gaussian'),('F','fm')]:
            path=d/'models'/method
            model=restored(path/'model.msgpack')
            digest=sha(path/'model.msgpack')
            assert digest==read(path/'fit.json')['sha256']
            def hidden(x,k):
                return np.asarray(encode(model['params']['encoder'],model['spectral'],model['stats']['norm'],x,k))
            features=[]
            for i in range(0,len(ids),8):
                ii=np.arange(i,i+8).clip(max=len(ids)-1)
                x=data['frames'][ids[ii]]
                block=hidden(x,pos[ii])
                if not i:
                    # Verify causal masking at the 25% prefix on each fitted encoder.
                    alt=x.copy()
                    alt[np.arange(x.shape[1])[None,:]>pos[ii,:1]]=0.
                    np.testing.assert_allclose(hidden(alt,pos[ii])[:,0],block[:,0],atol=1e-5,rtol=1e-5)
                features.append(block)
            h=np.concatenate(features)[:len(ids)]
            assert h.shape==(210,4,64)
            result[prefix+label]=dict(sha256=digest,measurements=[
                dict(prefix_pct=int(q),**measure(h[:,i])) for i,q in enumerate(pct)])
            note(s,prefix+label,'ridge readout complete')
    write(home(s)/'probe.json',seed=s,train=train.tolist(),test=test.tolist(),results=result)

if __name__=='__main__':
    import sys
    seed=int(sys.argv[1])
    probe(seed)
    play(seed)
