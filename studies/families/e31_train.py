"""Whole-layout Bridge estimator ablation with a fixed teacher target."""
import hashlib
import json
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from common import ROOT, REPO, note, write
from e30_train import T, net, runner, Full, CAP, dataset, expected_updates, sha, restored

ARMS=('cosine','infonce')
METHODS=('gaussian','fm')
SEEDS=(42,43,44)
def home(seed):
    return ROOT/f'models/E31-{seed}'
def teacher_dir(seed):
    return REPO/f'runs/darkpoint_order_1216/raw_s{seed}/teacher'
def read(path):
    return json.loads(path.read_text())

def targets(seed, data, split, receipt):
    tr=teacher_dir(seed)
    old=read(tr/'fit.json')
    checkpoint=tr/'policy.msgpack'
    previous=ROOT/f'models/E30-{seed}'
    assert read(previous/'labels.json')==receipt
    latent=read(previous/'latent/labels.json')
    assert sha(checkpoint)==old['sha256']==latent['teacher_sha256']
    cfg=T.TaskSettings(**old['settings'])
    assert cfg.context_mode=='latent' and cfg.context_size==18 and cfg.code_size==32
    train=split['train']
    # Each row must be a distinct physical task, including after hazard permutation.
    def map_key(x):
        return tuple([x[0].tobytes()]+sorted(y.tobytes() for y in x[1:]))
    assert len(set(map_key(x) for x in data['layout']))==len(data['layout'])
    emb=np.asarray(T.encode_context(restored(checkpoint),jnp.asarray(data['z']),cfg))
    assert emb.shape==(812,32) and np.isfinite(emb).all()
    center=emb[train].mean(0)
    labels=emb-center
    assert np.linalg.norm(labels,axis=1).min()>1e-5
    keys=labels[train]/np.linalg.norm(labels[train],axis=1,keepdims=True)
    scores=(keys@keys.T)[np.triu_indices(len(keys),1)]
    meta=dict(teacher=old['sha256'],center=center.tolist(),dim=32,
              target_hash=hashlib.sha256(emb.tobytes()).hexdigest(),
              e30_reference_hash=latent['z_sha256'],
              cosine_percentiles=np.quantile(scores,[.05,.5,.95]).tolist())
    return labels,meta

def train(seed):
    assert seed in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    net.configure_paper_model()
    p=Full('darkpoint',20,75)
    cfg=p.settings()
    data,parts,receipt=dataset()
    data['teacher_embedding'],meta=targets(seed,data,parts,receipt)
    assert data['z'].shape==(812,18)
    d=home(seed)
    d.mkdir(parents=True,exist_ok=True)
    write(d/'labels.json',**receipt,alignment=meta)
    note(seed,'TRAIN ONLY labels',meta['cosine_percentiles'],'native label hash matches A6000',
         meta['target_hash']==meta['e30_reference_hash'])
    args=SimpleNamespace(seed=seed,adapter_batch=8,adapter_epochs=16,attention='xla',
                         learner_attention='xla_block256',encoder_remat='on',nfe=16)
    updates=expected_updates(data['valid'],parts['train'],seed)
    for method in METHODS:
        for kind in ARMS:
            if (ROOT/'STOP').exists() or (ROOT/'PAUSE').exists():raise SystemExit(8)
            note('train',seed,kind,method)
            spec=dict(kind=kind,temperature=.2,weight=.1,teacher=meta['teacher'],
                      labels=meta['target_hash'],split=receipt['split_sha256'])
            model,result=runner.fit_adapter(args,p,cfg,data,parts,method,d/kind,
                                            receipt,sample_cap=CAP,alignment=spec)
            assert result['updates']==updates and result['sampled_transitions']==CAP
            assert set(model['params'])=={'encoder','head'}
            assert result['history_alignment']==spec
            assert sha(d/kind/'models'/method/'projection.msgpack')==result['projection_sha256']
            assert sha(teacher_dir(seed)/'policy.msgpack')==meta['teacher']
            note(seed,kind,method,'verified',result['test'])
if __name__=='__main__':train(int(sys.argv[1]))
