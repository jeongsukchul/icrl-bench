"""Audit the E177 roll-ins and their labels independently of the training process."""
from parity_spec import *
import numpy as np
import hashlib

def audit(s):
    from official_env import labels
    d=modeldir(177,s)
    coverage=json.loads((d/'ASTEROID.coverage').read_text())
    with np.load(out(177)/'train.npz') as f:train={k:f[k] for k in f.files if k!='level'}
    h=hashlib.sha256();files={};wait=0
    row=np.arange(64)
    for k in range(10):
        rng=np.random.default_rng([s,177,k])
        ix=rng.permutation(256)[:64]
        rng.random((64,20))
        idx=np.r_[rng.permutation(1280)+k*1280,rng.integers(1280*(k+1),size=64*400-1280)]
        rng.shuffle(idx)
        h.update(ix.tobytes()+idx.tobytes())
        p=d/f'stage{k}.npz'
        files[p.name]=digest(p)
        with np.load(p) as f:x,q,y,z,t=[f[str(i)] for i in range(5)]
        w={key:v[ix] for key,v in train.items()}
        np.testing.assert_array_equal(w['world'],z)
        np.testing.assert_array_equal(x[:,-20:,:41].reshape(1280,41),q)
        np.testing.assert_array_equal(np.tile(np.arange(k*20,k*20+20),64),t)
        assert x.shape==(64,(k+1)*20,83)
        states=[]
        for time in range(20*(k+1)):
            trial,step=divmod(time,20)
            if step==0:
                node=w['stones'][:,trial].copy()
                inv=np.ones((64,12),int)
                pots=w['pots'][:,trial]
            if trial==k:states.append(np.c_[node,inv])
            token=x[:,time]
            stone=w['obs'][row[:,None],node].reshape(64,15)
            potion=np.stack([np.where(inv,pots/3.-1.,1.),1-inv],-1).reshape(64,24)
            np.testing.assert_allclose(token[:,:41],np.c_[stone,potion,np.full(64,trial/10),np.full(64,step/20)],atol=1.e-6)
            acts=token[:,41:81]
            a=acts.argmax(-1)
            np.testing.assert_array_equal(acts,np.eye(40)[a])
            slot=(a-1).clip(0)//13
            item=(a-1).clip(0)%13-1
            cur=node[row,slot]
            assert ((a==0)|(cur<8)).all()
            dose=(a>0)&(item>=0)
            submit=(a>0)&(item<0)
            assert inv[row[dose],item[dose]].all()
            np.testing.assert_array_equal(token[:,81],np.full(64,step==19))
            np.testing.assert_allclose(token[:,82],np.where(submit,w['pay'][row,cur.clip(0,7)],0)/15,atol=1.e-6)
            node[submit,slot[submit]]=8
            node[dose,slot[dose]]=w['moves'][row[dose],cur[dose],pots[dose,item[dose]]]
            inv[dose,item[dose]]=0
        target,_=labels(dict(w,pots=w['pots'][:,k:k+1]),np.stack(states,1)[:,None])
        np.testing.assert_array_equal(target.ravel(),y)
        wait+=int((y==0).sum())
    assert wait==coverage['noops'] and h.hexdigest()==coverage['assignment']
    return dict(files=files,noops=wait,assignment=h.hexdigest(),steps=70400,labels=12800)
if __name__=='__main__':
    for s in SEEDS:
        result=audit(s)
        write(ROOT/f'checks/E195-cache{s}.json',**result)
        note(s,result['assignment'],result['noops'])

def verify(s):
    check(195)
    manifest=json.loads((out(195)/'manifest.json').read_text())
    assert evaluation_seed(195)==2026124177
    for fn,sha in manifest['banks'].items():assert digest(out(177)/fn)==sha
    for fn,sha in manifest['cache'][str(s)]['files'].items():assert digest(modeldir(177,s)/fn)==sha
    assert hashlib.sha256(b''.join((ROOT/f'checks/E195-cache{n}.json').read_bytes() for n in SEEDS)).hexdigest() in REPLAY_PLAN.read_text()
    assert json.loads((ROOT/f'checks/E195-cache{s}.json').read_text())==manifest['cache'][str(s)]

def register195():
    check(177)
    d=out(195)
    d.mkdir(exist_ok=False)
    (d/'registered.md').write_bytes(REPLAY_PLAN.read_bytes())
    cache={s:json.loads((ROOT/f'checks/E195-cache{s}.json').read_text()) for s in SEEDS}
    write(d/'manifest.json',experiment_id='E195',comparison_suite='Alchemy-E195',comparison_variable='estimator',
          baseline='Point',methods=methods(195),seeds=SEEDS,eval_seed=evaluation_seed(195),trials_per_split=128,
          attempt=1,updates=4000,labels=12800,batch_size=64,K=10,H=20,splits=splits(195),expected_split_files=24,
          tags=['paired-eval','matched-labels','asteroid-replay'],cache=cache,protocol=digest(REPLAY_PLAN),
          banks={f:digest(out(177)/f) for f in ('train.npz','ID.npz','OOD.npz')},
          trigger='replay195_report.py validates all 24 arrays',template='verdict, provenance, contrasts, all curves, training, seeds, W&B')
    for s in SEEDS:
        modeldir(195,s).mkdir(parents=True,exist_ok=False)
        verify(s)
    with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
        f.write('\n- E195 · Alchemy ASTEROID same history · [protocol](protocols/20261221_asteroid_replay.md) · [registration](../runs/track_a_1215/families_1218/reports/E195/manifest.json) · 42–44 · 2026124177 · K10 H20\n')
    write(d/'tested',cache_verified=True)
