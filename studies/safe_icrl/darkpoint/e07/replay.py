"""Reconstruct E05 histories. A failure never becomes an eligible E07 observation."""
from capture import *
import os
from pathlib import Path

def load_models(s):
    d=OUT/f'inference_{s}'
    trained=read(d/'trained.json')
    ctrl,cfg,tc=teacher(s)
    models=[]
    for label in METHODS:
        m='gmm' if label.startswith('gmm') else label
        fn=d/label/'models'/m/'model.msgpack'
        r=trained[label]
        assert r['sha256']==sha(fn) and tc==r['teacher_sha256']
        assert r['updates']==813 and r['sampled_transitions']==CAP
        models.append(restored(fn))
        jax.tree.map(np.testing.assert_array_equal,models[0]['stats'],models[-1]['stats'])
    return ctrl,cfg,tc,models

def capture_all(seeds):
    if not __debug__ or 'A6000' not in jax.devices()[0].device_kind:
        raise RuntimeError('E05 requires original runtime and checks')
    p=Protocol('darkpoint',K,H)
    run=None
    for s in seeds:
        if (ROOT/'STOP').exists():break
        ctrl,cfg,tc,models=load_models(s)
        agents=(jax.tree.map(lambda *x:j.stack(x),*[m['params']['encoder'] for m in models]),
                jax.tree.map(lambda *x:j.stack(x),*[m['spectral'] for m in models]),
                models[0]['stats'],[m['params']['head'] for m in models])
        if run is None:run=compiled(p,cfg)
        folder=ROOT/'matched'/str(s)
        folder.mkdir(exist_ok=True,parents=True)
        for sp in SPLITS:
            path=folder/f'trace_{sp}.npz'
            orig=OUT/f'inference_{s}'/f'{sp}.npz'
            if path.is_file():
                with np.load(path) as z:
                    assert z['original']==sha(orig) and z['capture']==sha(ROOT/'capture.py') and z['replay']==sha(__file__)
                continue
            note('capture',s,sp)
            with np.load(orig) as a:
                assert a['teacher_sha']==tc and a['eval_seed']==ES and tuple(a['names'])==METHODS
                assert a['source']==sha(ROOT/'eval.py')
                assert tuple(a['adapter_sha'])==tuple(read(orig.parent/'trained.json')[m]['sha256'] for m in METHODS)
                x,b,q,eps,_,_=draws(p,sp)
                for v,k in [(x,'layouts'),(b,'budgets'),(q,'seeds'),(codes(ctrl,cfg,x,'goal'),'true_code')]:
                    np.testing.assert_array_equal(v,a[k])
                book,(trace,frames,evidence,start)=run(ctrl,agents,x,b,q,eps,j.asarray(a['residual']),j.asarray(a['mixture_uniform']))
                y=aggregate(trace)
                for v,k in zip(y,('reward','cost','length')):
                    np.testing.assert_array_equal(v,a[k])
                np.testing.assert_array_equal(book.reshape(M,N,K,32),a['proposals'])
                start=np.asarray(start).T
                assert (start.sum(1)==K).all()
                pos=np.where(start)[1].reshape(M,N,K)
                np.testing.assert_array_equal(pos[:,:,1:],np.cumsum(y[2],-1)[:,:,:-1])
                evidence=np.asarray(evidence).transpose(1,0,2)[start].reshape(M,N,K,-1)
                frames=np.asarray(frames).transpose(1,2,0,3)
                assert np.isfinite(evidence).all() and np.isfinite(frames).all()
                np.testing.assert_array_equal(frames[:,:,0],np.broadcast_to(frames[:1,:,0],frames[:,:,0].shape))
                assert (evidence[:,:,0]==0).all()
                note('exact',s,sp,frames.shape)
                save(path,frames=frames,evidence=evidence,pos=pos,original=sha(orig),capture=sha(ROOT/'capture.py'),replay=sha(__file__))
                note('eligible',s,sp)
if __name__=='__main__':capture_all(list(map(int,sys.argv[1:])))
