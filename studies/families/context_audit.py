"""Read-only E124 integrity checks on CPU. No training or policy selection."""
from context_spec import *
import numpy as np
import json
import jax
import jax.numpy as j
from icrl_bench.pipelines.crax_posterior import Protocol
from icrl_bench.context import native_latent_teacher as teacher_model
from icrl_bench.artifacts import restored
from e49_specs import teacher
from e30_train import ARCHIVE,INPUT,LABEL_SHA
from types import SimpleNamespace
from prefix_world import Game
from context_report import get,AST

def check_context():
    with np.load(ARCHIVE) as f:
        maps=f['layout']
    ids=json.loads((INPUT/'split.json').read_text())['train']
    def xy(maps):
        return Protocol.context(SimpleNamespace(context_size=18,velocity=False),maps)
    import hashlib
    assert hashlib.sha256(xy(maps).tobytes()).hexdigest()==LABEL_SHA
    np.testing.assert_array_equal(xy(maps)[ids],Game.target(SimpleNamespace(e=80,sets={'train':{'world':maps[ids]} })))
    observed=set(map(bytes,maps.astype('f')))
    for s in SEEDS:
        ck=teacher(s)/'policy.msgpack'
        meta=json.loads((ck.parent/'fit.json').read_text())
        assert digest(ck)==meta['sha256']
        cfg=teacher_model.TaskSettings(**meta['settings'])
        ctrl=restored(ck)
        assert cfg.context_mode=='latent' and cfg.latent_dim==32
        def z(world):
            return np.asarray(teacher_model.encode_context(ctrl,j.asarray(xy(world)),cfg))
        train=z(maps[ids])
        with np.load(modeldir(E,s)/'DarkPointStandard.npz') as f:
            np.testing.assert_allclose(f['center'],train.mean(0),atol=3e-6)
            np.testing.assert_allclose(f['scale'],np.maximum(train.std(0),1e-4),atol=3e-6)
        for sp in SPLITS:
            refs=[]
            for src in SOURCES:
                path=out(E)/f'{s}_{sp}_{src}.npz'
                if not path.exists():continue
                with np.load(path) as f:
                    assert observed.isdisjoint(map(bytes,f['worlds'].astype('f')))
                    ref=f['ref']
                    np.testing.assert_allclose(ref,z(f['worlds']),atol=3e-6)
                    refs.append(ref)
            if len(refs)==2:np.testing.assert_array_equal(*refs)
            print('DarkPoint original contexts, z and archived-map exclusion',s,sp,len(refs))
    for e,s in itertools.product(TASK,SEEDS):
        for h in HEADS:
            meta=json.loads(file(e,s,'Full',h).with_suffix('.input.json').read_text())
            assert meta['source']==digest(REPO/'studies/families/reward_fit.py')
            assert meta['length']==1500
    print('E123 training source hashes and context limits verified')

def check_results():
    for e,sp,s in itertools.product(TASK,SPLITS,SEEDS):
        for v,h in arms(e):
            d=get(e,s,v,h,sp)
            for src in SOURCES:
                t=src+'_'
                idx=d[t+'index']
                if not len(idx):continue
                for phase in range(3):
                    samples=d[t+f'draws{phase}'].astype(float)
                    y=d[t+'goal'][:,None,None,:]
                    mae=np.abs(samples-y).mean((2,3))
                    # Pairwise CRPS computed independently of the sort implementation.
                    avg=np.zeros_like(mae)
                    for k in range(32):
                        avg+=np.abs(samples-samples[:,:,k:k+1]).mean((2,3))/32
                    stats=d[t+f'stats{phase}']
                    np.testing.assert_allclose(mae-.5*avg,stats[:,3:5],atol=2e-6)
                    lo,hi=np.percentile(samples[:,0],[5,95],axis=1)
                    truth=y[:,0,0]
                    np.testing.assert_array_equal(((truth>=lo)&(truth<=hi)).mean(-1),stats[:,7])
        print('all arms, phases, matched prefixes and CRPS',TASK[e],sp,s)

if __name__=='__main__':
    assert jax.default_backend()=='cpu'
    check_context()
    if len(list((ROOT/'raw').glob('E124-*.npz')))==228:check_results()
