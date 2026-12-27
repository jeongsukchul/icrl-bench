"""Matched posterior fits, one split and teacher per seed. Only the head changes."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import json,sys
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
import run_crax_multitask_posterior as exp
from icrl_bench.context.estimators import native_direct_z as native, posterior as post
from icrl_bench.pipelines.crax_posterior import Protocol
from icrl_bench.context import native_latent_teacher as T
from icrl_bench.artifacts import sha, restored, atomic
from icrl_bench.learners.scared import model as net
from spec import K,H,OUT,ROOT,read,note
CAP=8014774
METHODS=('gaussian','gmm1','gmm4','fm')
B=ROOT/'inputs'
archive=Path.home()/'safe-rl-bench-paired-20261213/preparation/archive/data.npz'

def teacher(s):
    p=B/f'goal_s{s}'
    fit=read(p/'fit.json')
    assert sha(p/'policy.msgpack')==fit['sha256']
    return restored(p/'policy.msgpack'),T.TaskSettings(**fit['settings']),fit['sha256']

def run(s):
    assert len(jax.devices())==1 and 'A6000' in jax.devices()[0].device_kind
    net.configure_paper_model()
    out=OUT/f'inference_{s}'
    out.mkdir(exist_ok=True,parents=True)
    ctrl,cfg,tc=teacher(s)
    receipt=read(B/'fit.json')
    assert sha(archive)==receipt['sha256']
    with np.load(archive) as f:
        data={k:f[k] for k in ('layout','valid','frames','evidence')}
    data['z']=np.asarray(T.encode_context(ctrl,j.asarray(data['layout']).at[:,1:].set(0).reshape(-1,18)/1.5,cfg))
    split={k:np.array(v,dtype=int) for k,v in read(B/'split.json').items()}
    assert len(split['train'])==648
    assert sorted(np.concatenate(list(split.values())))==list(range(len(data['layout'])))
    p=Protocol('darkpoint',K,H)
    args=SimpleNamespace(seed=s,adapter_batch=8,adapter_epochs=16,attention='xla',learner_attention='xla_block256',encoder_remat='on',nfe=16)
    net0=native.MixtureHead
    training={}
    for label in METHODS:
        note('fit',s,label)
        with ExitStack() as st:
            if label=='gmm1':
                for module in (native,post):
                    st.enter_context(patch.object(module,'MixtureHead',lambda d:net0(d,components=1)))
            method='gmm' if label.startswith('gmm') else label
            model,report=exp.fit_adapter(args,p,cfg,data,split,method,out/label,dict(receipt,teacher_sha256=tc),sample_cap=CAP)
            assert report['teacher_sha256']==tc and report['updates']==813 and report['sampled_transitions']==CAP
            assert np.isfinite(list(report['test'].values())).all()
            count=sum(x.size for x in jax.tree.leaves(model['params']))
            training[label]=dict(params=int(count),**report)
            atomic(out/'progress.json',training)
            note(s,label,count,report['test'])
    atomic(out/'trained.json',training)
if __name__=='__main__':run(int(sys.argv[1]))
