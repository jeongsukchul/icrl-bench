"""Offline supervision. Never condition a head on a hand-built belief or event summary."""
import sys, json
from types import SimpleNamespace
from e49_specs import ARMS, SEEDS, OUT, PROTOCOL, ROOT, folder, teacher
from e30_train import (T, net, runner, CAP, dataset, expected_updates, sha, restored,
                       m, jax, j, np, note, write)

def train(seed,method):
    assert method in ARMS and seed in SEEDS
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    assert PROTOCOL.read_bytes()==(OUT/'final_protocol.md').read_bytes()
    net.configure_paper_model()
    p=m.Protocol('darkpoint',20,75)
    p.evidence_size=0
    data,split,receipt=dataset()
    x=data['frames']
    assert x.shape==(812,1500,34) and p.frame_size==34 and net.WIDTH==64
    # The auxiliary tensor has width zero even in the validation pipeline.
    data['evidence']=np.empty((*x.shape[:2],0),np.float32)
    old=json.loads((teacher(seed)/'fit.json').read_text())
    ck=teacher(seed)/'policy.msgpack'
    assert sha(ck)==old['sha256']
    cfg=T.TaskSettings(**old['settings'])
    assert cfg.context_size==18 and cfg.code_size==32 and cfg.public_size==26
    data['z']=np.asarray(T.encode_context(restored(ck),j.asarray(data['z']),cfg))
    receipt.update(teacher_sha256=old['sha256'],target='E(full18)')
    ref=json.loads((ROOT/f'models/E30-{seed}/latent/labels.json').read_text())
    assert all(receipt[k]==ref[k] for k in receipt)
    assert data['z'].shape==(812,32) and np.isfinite(data['z']).all()
    assert m.condition(method,j.zeros((1,64)),j.zeros((1,0))).shape==(1,64)
    d=folder(seed)
    d.mkdir(parents=True,exist_ok=True)
    write(d/f'{method}-labels.json',**receipt,zero_evidence=True,protocol=sha(PROTOCOL))
    args=SimpleNamespace(seed=seed,adapter_batch=8,adapter_epochs=16,attention='xla',
        learner_attention='xla_block256',encoder_remat='on',nfe=16)
    note('E49 Train',seed,method,'Causal only',x.shape)
    _,fit=runner.fit_adapter(args,p,cfg,data,split,method,d,receipt,sample_cap=CAP)
    assert fit['updates']==expected_updates(data['valid'],split['train'],seed)
    assert fit['sampled_transitions']==CAP and fit['new_simulator_steps']==0
    note('Verified',method,fit['updates'],fit['seconds'])
if __name__=='__main__':
    train(int(sys.argv[1])%100,sys.argv[2])
