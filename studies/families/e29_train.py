"""E29. Supervise actor and value networks on raw goal XY. No task encoder is initialized."""
from common import REPO,ROOT,note,write
import sys,json
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import jax
import jax.numpy as j
import run_crax_multitask_posterior as runner
import icrl_bench.pipelines.crax_posterior as m
from icrl_bench.artifacts import sha
from icrl_bench.learners.scared import model as net
from icrl_bench.context import native_latent_teacher as T

OLD=ROOT.parent/'transfer_interventions_1217'
INPUT=OLD/'estimator'/'inputs'
ARCHIVE=REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz'
CAP=8014774
def folder(s):
    d=ROOT/'models'/f'E29-{s}'
    d.mkdir(parents=True,exist_ok=True)
    return d

class XY(m.Protocol):
    def __init__(self,name,episodes,horizon,**kw):
        super().__init__(name,episodes,horizon,**kw)
        assert self.name=='darkpoint' and self.public_size==26
        self.context_size=2
    def context(self,x):
        return j.asarray(x)[:,0,:]/1.5
    def settings(self,**kw):
        kw.update(context_mode='raw',latent_dim=2)
        return super().settings(**kw)

def dataset():
    receipt=json.loads((INPUT/'fit.json').read_text())
    assert sha(ARCHIVE)==receipt['sha256']
    with np.load(ARCHIVE) as pack:
        data={k:pack[k] for k in ('frames','valid','layout','evidence')}
    data['z']=data['layout'][:,0,:].copy()/np.float32(1.5)
    parts={k:np.array(v,dtype=int) for k,v in json.loads((INPUT/'split.json').read_text()).items()}
    assert sorted(np.concatenate(list(parts.values())))==list(range(len(data['z'])))
    assert len(parts['train'])==648 and data['z'].shape==(812,2)
    # The old archive's rollout policy is provenance only. The labels do not depend on its weights.
    import hashlib
    label_sha=hashlib.sha256(data['z'].tobytes()).hexdigest()
    return data,parts,dict(sha256=receipt['sha256'],teacher_sha256=label_sha,raw_xy_sha256=label_sha,
                           rollin_sha256=receipt['teacher_sha256'],target='layout[:,0,:] / 1.5',split_sha256=sha(INPUT/'split.json'))

def train(seed,stage):
    net.configure_paper_model()
    p=XY('darkpoint',20,75)
    cfg=p.settings()
    assert cfg.code_size==2 and cfg.context_mode=='raw'
    params=T.initialize(m.key(seed,11),cfg)
    assert 'encoder' not in params and set(params)=={'actor','reward_value','cost_value'}
    layout=j.arange(36,dtype=j.float32).reshape(2,9,2)/40
    np.testing.assert_allclose(T.encode_context(params,p.context(layout),cfg),layout[:,0]/1.5)
    np.testing.assert_array_equal(p.context(layout),p.context(layout.at[:,1:].set(-1.0)))
    assert T.action_from_code(params,j.zeros((2,p.public_size)),p.context(layout),cfg)[0].shape==(2,2)
    d=folder(seed)
    args=SimpleNamespace(seed=seed,task='darkpoint',horizon=75,teacher_steps=2000000,teacher_worlds=128,
              val_worlds=32,comparison_samples=1,adapter_batch=8,adapter_epochs=16,attention='xla',
              learner_attention='xla_block256',encoder_remat='on',nfe=16)
    if stage=='check':
        data,split,receipt=dataset()
        print('raw',cfg,receipt,'n',len(split['test']),list(params))
        return
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    if stage=='teacher':
        note('E29 raw goal teacher start',seed)
        with patch.object(m,'Protocol',XY):
            policy,settings,fit=runner.fit_teacher(args,p,d)
        assert settings.context_mode=='raw' and settings.code_size==2 and 'encoder' not in policy
        assert 2000000-75<fit['steps']<=2000000
        note('E29 raw teacher complete',seed,fit['steps'])
    elif stage=='fit':
        data,split,receipt=dataset()
        write(d/'raw_labels.json',**receipt)
        for name in ('fm','gaussian'):
            note('E29 direct goal estimator',seed,name)
            _,res=runner.fit_adapter(args,p,cfg,data,split,name,d,receipt,sample_cap=CAP)
            assert res['updates']==813 and res['sampled_transitions']==CAP
        note('E29 XY fit complete',seed)
    else: raise ValueError(stage)
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2])
