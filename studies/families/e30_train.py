"""E30 full-context direct FM and matched encoded-context reference."""
from common import REPO,ROOT,note,write
from types import SimpleNamespace
from unittest.mock import patch
import sys,json,hashlib,math
import numpy as np
import jax
import jax.numpy as j
import run_crax_multitask_posterior as runner
from icrl_bench.pipelines import crax_posterior as m
from icrl_bench.artifacts import sha,restored
from icrl_bench.context import native_latent_teacher as T
from icrl_bench.learners.scared import model as net

CAP=8014774
INPUT=ROOT.parent/'transfer_interventions_1217'/'estimator'/'inputs'
ARCHIVE=REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz'
LABEL_SHA='2006bb40486fa9640544c81b29eebf1f4e93e1720954fac224ba20a23210d099'
def folder(s):
    d=ROOT/'models'/f'E30-{s}'
    d.mkdir(parents=True,exist_ok=True)
    return d
class Full(m.Protocol):
    def settings(self,**kw):
        assert self.context_size==18 and self.public_size==26
        kw.update(context_mode='raw',latent_dim=18)
        return super().settings(**kw)

def dataset():
    receipt=json.loads((INPUT/'fit.json').read_text())
    assert sha(ARCHIVE)==receipt['sha256']
    with np.load(ARCHIVE) as pack:
        data={k:pack[k] for k in ('frames','valid','layout','evidence')}
    assert data['layout'].shape==(812,9,2)
    data['z']=data['layout'].reshape(-1,18).copy()/np.float32(1.5)
    parts={k:np.array(v,dtype=int) for k,v in json.loads((INPUT/'split.json').read_text()).items()}
    assert sorted(np.concatenate(list(parts.values())))==list(range(len(data['z'])))
    assert len(parts['train'])==648 and np.all(np.std(data['z'][parts['train']],axis=0)>.05)
    label_sha=hashlib.sha256(data['z'].tobytes()).hexdigest()
    assert label_sha==LABEL_SHA
    return data,parts,dict(sha256=receipt['sha256'],teacher_sha256=label_sha,raw_context_sha256=label_sha,
                       rollin_sha256=receipt['teacher_sha256'],target='all 9 XY pairs, native order, divided by 1.5',
                       split_sha256=sha(INPUT/'split.json'))

def expected_updates(valid,tr,seed):
    seen=steps=0
    for ep in range(1,17):
        order=np.random.default_rng([seed,ep]).permutation(tr)
        for ids in order.reshape(-1,8):
            seen+=int(valid[ids].sum())
            steps+=1
            if seen>=CAP:return steps
    raise RuntimeError('archive short')

def train(seed,stage):
    net.configure_paper_model()
    p=Full('darkpoint',20,75)
    cfg=p.settings()
    assert cfg.code_size==18 and cfg.context_mode=='raw'
    params=T.initialize(m.key(seed,11),cfg)
    assert set(params)=={'actor','reward_value','cost_value'}
    # Each coordinate must reach the matching slot, including hazard 8 Y.
    layout=j.eye(18).reshape(18,9,2)
    code=T.encode_context(params,p.context(layout),cfg)
    np.testing.assert_allclose(code,np.eye(18)/1.5)
    assert T.action_from_code(params,j.zeros((18,26)),code,cfg)[0].shape==(18,2)
    for sub in params.values():
        assert any(v.shape==(44,128) for v in jax.tree.leaves(sub))
    d=folder(seed)
    if stage=='check':
        data,split,receipt=dataset()
        print('full18',cfg,receipt,'updates',[expected_updates(data['valid'],split['train'],s) for s in (42,43,44)])
        return
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    note('E30 full18 verified actor / reward value / cost value 44 inputs',seed,stage)
    args=SimpleNamespace(seed=seed,task='darkpoint',horizon=75,teacher_steps=2000000,teacher_worlds=128,
              val_worlds=32,comparison_samples=1,adapter_batch=8,adapter_epochs=16,attention='xla',
              learner_attention='xla_block256',encoder_remat='on',nfe=16)
    if stage=='teacher':
        with patch.object(m,'Protocol',Full):
            policy,settings,fit=runner.fit_teacher(args,p,d)
        assert settings.context_mode=='raw' and settings.code_size==18 and 'encoder' not in policy
        assert 2000000-75<fit['steps']<=2000000
        note('E30 teacher complete',seed,fit['steps'])
        return
    assert stage in ('fit','zfit')
    data,split,receipt=dataset()
    if stage=='zfit':
        tr=REPO/f'runs/darkpoint_order_1216/raw_s{seed}/teacher'
        old=json.loads((tr/'fit.json').read_text())
        assert sha(tr/'policy.msgpack')==old['sha256']
        cfg=T.TaskSettings(**old['settings'])
        assert cfg.context_mode=='latent' and cfg.context_size==18 and cfg.code_size==32
        data['z']=np.array(T.encode_context(restored(tr/'policy.msgpack'),j.asarray(data['z']),cfg))
        receipt.update(teacher_sha256=old['sha256'],target='E(full18)',z_sha256=hashlib.sha256(data['z'].tobytes()).hexdigest())
        d=d/'latent'
        d.mkdir(exist_ok=True)
    write(d/'labels.json',**receipt)
    expected=expected_updates(data['valid'],split['train'],seed)
    for name in ('fm','gaussian'):
        note('E30 estimator',stage,seed,name,data['z'].shape,'updates',expected)
        _,res=runner.fit_adapter(args,p,cfg,data,split,name,d,receipt,sample_cap=CAP)
        assert res['updates']==expected and res['sampled_transitions']==CAP
    note('E30 fit complete',stage,seed)
if __name__=='__main__':train(int(sys.argv[1])%100,sys.argv[2])
