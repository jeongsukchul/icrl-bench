"""CPU preflight. No production runs or test-driven tuning."""
from tempfile import TemporaryDirectory
from pathlib import Path
import jax
import numpy as np
from types import SimpleNamespace
from e31_train import SEEDS, METHODS, ARMS, net, dataset, targets, runner, ROOT, Full, restored

def check():
    assert jax.default_backend()=='cpu'
    net.configure_paper_model()
    data,parts,receipt=dataset()
    for s in SEEDS:
        y,meta=targets(s,data,parts,receipt)
        stats=restored(ROOT/f'models/E30-{s}/latent/models/fm/model.msgpack')['stats']
        print('max center delta',np.max(np.abs(np.array(meta['center'])-stats['z_mean'])))
        np.testing.assert_allclose(meta['center'],stats['z_mean'],atol=3e-4)
        print(s, meta['cosine_percentiles'], 'unique layouts and center OK')
    p=Full('darkpoint',20,75)
    split={k:v[:8] for k,v in parts.items()}
    for k in ('frames','valid','evidence'):
        data[k]=data[k][:,:16]
    data['teacher_embedding']=y
    args=SimpleNamespace(seed=s,adapter_batch=8,adapter_epochs=1,attention='xla',
                         learner_attention='xla',encoder_remat='on',nfe=16)
    with TemporaryDirectory(dir=ROOT/'tmp') as tmp:
        def run(method,name,spec=None):
            model,fit=runner.fit_adapter(args,p,p.settings(),data,split,method,Path(tmp)/name,receipt,
                                        sample_cap=113,alignment=spec)
            assert fit['sampled_transitions']==113 and fit['updates']==1
            assert set(model['params'])=={'encoder','head'}
            return model['params']
        for method,kind in zip(METHODS,ARMS):
            base=run(method,'base')
            zero=run(method,'zero',dict(kind=kind,temperature=.2,weight=0.))
            active=run(method,'active',dict(kind=kind,temperature=.2,weight=.1))
            def diff(x,y):
                return max(jax.tree.leaves(jax.tree.map(lambda a,b:float(np.max(np.abs(np.asarray(a)-b))),x,y)))
            print(method,kind,'maximum update deviations',diff(base,zero),diff(base,active))
            assert diff(base,zero)<1e-5 and diff(base,active)>1e-5
if __name__=='__main__':check()
