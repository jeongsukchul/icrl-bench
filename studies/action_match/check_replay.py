"""Identify the first point of divergence with the E20 implementation on the development shard."""
from settings import *
from handoff import agents, Protocol, N, K, H, key, aggregate
from discovery import compile_play as original
import jax
import jax.numpy as j
import importlib.util

def diagnose():
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    path=ROOT/'checks/dev1'
    assert sha(path/'drive.py')==read(path/'inputs.json')['studies/action_match/drive.py']
    modspec=importlib.util.spec_from_file_location('dev1',path/'drive.py')
    mod=importlib.util.module_from_spec(modspec)
    modspec.loader.exec_module(mod)
    ctrl,cfg,models,*_=agents(42)
    p=Protocol('darkpoint',K,H)
    with np.load(OLD/'raw/E20-42-ID-201.npz') as old:
        es=int(old['eval_seed'])
        args=(ctrl,models,*[j.asarray(old[k]) for k in ('layouts','budgets','seeds','action_noise','noise')])
        extra=j.concatenate([jax.random.normal(key(es,201+offset),(N,K,16,32)) for offset in (3000,4000)],axis=2)
        keys=j.stack([jax.random.split(key(es,201+off),N*K).reshape(N,K,2) for off in (3000,4000)],2)
        a=original(p,cfg)(*args,extra,j.int32(0))
        np.testing.assert_array_equal(aggregate(a[0])[:,0],np.stack([old[k][0] for k in ('reward','cost','length')]))
        print('E20 GG confirmed')
        b=mod.compile_play(p,cfg)(*args,keys,j.int32(0))
        di={}
        for name,k in [('actions',4),('frames',5),('z',6)]:
            delta=abs(np.asarray(a[k])-np.asarray(b[k])).max(axis=(1,2))
            if np.any(delta):
                first=np.nonzero(delta)[0][0]
                di[name]={'first':int(first),'max_at_first':float(delta[first]),'max':float(delta.max())}
        print(di)
        store(path/'comparison.json',di)
if __name__=='__main__': diagnose()
