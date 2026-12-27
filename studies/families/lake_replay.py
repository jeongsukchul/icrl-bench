"""E210. Recover one E190 collector and share its frozen training records per seed."""
import sys,time,json,gc
import numpy as np
from parity_spec import *

I=210
PROTOCOL=REPO/'research/protocols/20261221_lake_replay.md'
def read(f):return json.loads(f.read_text())
def guard():
    check(190)
    assert digest(PROTOCOL)==digest(out(I)/'registered.md')==read(out(I)/'manifest.json')['protocol']
def register():
    check(190)
    d=out(I)
    d.mkdir(exist_ok=False)
    (d/'registered.md').write_bytes(PROTOCOL.read_bytes())
    originals={}
    for s in SEEDS:
        modeldir(I,s).mkdir(parents=True,exist_ok=False)
        a=modeldir(190,s)/'ASTEROID.msgpack'
        assert digest(a)==read(a.with_suffix('.json'))['sha']
        originals[s]=dict(checkpoint=digest(a),metadata=digest(a.with_suffix('.json')),coverage=digest(a.with_suffix('.coverage')))
    write(d/'manifest.json',experiment_id='E210',task='MetaFrozenLake',baseline='Point',comparison_suite='LakeReplay-E210',
          comparison_variable='estimator',attempt=1,methods=METHODS[2:],references=METHODS,source=originals,
          eval_seed=evaluation_seed(190),trials_per_split=64,K=10,H=36,seeds=SEEDS,updates=4000,batch_size=64,labels=640,
          threshold=.3,splits=splits(190),expected_split_files=48,reference_split_files=72,protocol=digest(PROTOCOL),
          tags=['MetaFrozenLake','paired-eval','matched-labels','asteroid-replay'],trigger='parity_finish after all seed and source checks',
          template='decision, paired contrasts, full curves, per seed, supervision, W&B')
    with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
        f.write(f'\n- E210 MetaFrozenLake ASTEROID replay · [Design](protocols/{PROTOCOL.name}) · [Registration](../runs/track_a_1215/families_1218/reports/E210/manifest.json) · 42–44 · evaluation 2026124190 · K10 H36 · 640 labels\n')
    guard()

class Order:
    protocol=PROTOCOL
    cache_online=True
    full=False
    check=staticmethod(guard)
    def __init__(self,s,m):
        self.folder=self.inputs=modeldir(I,s)
        self.replay=m!='ASTEROID'

def source(s,g=None):
    guard()
    old=modeldir(190,s)
    d=modeldir(I,s)
    orig=read(out(I)/'manifest.json')['source'][str(s)]
    for name,ext in zip(('checkpoint','metadata','coverage'),('msgpack','json','coverage')):
        assert digest(old/('ASTEROID.'+ext))==orig[name]
    assert digest(d/'ASTEROID.msgpack')==orig['checkpoint']
    prev=read(old/'ASTEROID.json')
    now=read(d/'ASTEROID.json')
    assert now['sha']==prev['sha'] and now['protocol']==digest(PROTOCOL)
    assert len(prev['rows'])==len(now['rows'])==10
    for a,b in zip(prev['rows'],now['rows']):
        assert all(a[k]==b[k] for k in a if k!='train/seconds')
    ref=read(old/'ASTEROID.coverage')
    assert ref==read(d/'ASTEROID.coverage') and ref['labels']==640
    cache={k.name:digest(k) for k in sorted(d.glob('stage*.npz'))}
    assert len(cache)==10
    result=dict(**ref,cache=cache,checkpoint=now['sha'])
    proof=d/'history.json'
    if g is not None:
        target=g.target()
        for j in range(10):
            ids=np.random.default_rng([s,177,j]).permutation(g.ntrain)[:64]
            with np.load(d/f'stage{j}.npz') as a:
                x,q,y,z,t=(a[str(u)] for u in range(5))
                assert x.shape[0]==64 and x.shape[-1]==12 and q.shape==(64,4)
                assert z.shape==(64,64) and y.shape==t.shape==(64,)
                assert np.all((t>=0)&(t<x.shape[1]))
                np.testing.assert_array_equal(x[np.arange(64),t,:4],q)
                np.testing.assert_array_equal(z,target[ids])
                assert np.all(np.rint(q[:,2]*10)==j)
                r,c=np.rint(q[:,:2]*6).astype(int).T
                np.testing.assert_array_equal(y,g.sets['train']['oracle'][ids,r,c])
        if not proof.exists():write(proof,**result)
    assert read(proof)==result
    return result

def run(s):
    import jax
    from parity_run import train,Matched
    from parity_world import make
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    guard()
    g=make(190,s)
    for m in METHODS[1:]:
        guard()
        if m!='ASTEROID':source(s)
        ag=Matched(g,m)
        params=train(g,190,s,m,ag,Order(s,m))
        if m=='ASTEROID':
            proof=source(s,g)
            note('collector reproduced',s,proof['checkpoint'],proof['available'])
        else:
            ref=source(s)
            cov=read(modeldir(I,s)/(m+'.coverage'))
            assert all(cov[k]==ref[k] for k in ('assignment','labels'))
            run_eval=g.make_roll(ag,False)
            for sp in splits(190):
                guard()
                path=raw(I,s,m,sp)
                if path.exists():continue
                tic=time.monotonic()
                r,c,y,l=map(np.asarray,run_eval(params,sp,np.arange(64),10,0,evaluation_seed(190)))
                assert r.shape==y.shape==l.shape==(64,10) and np.array_equal(r,y)
                w={k:g.sets[sp][k] for k in ('world','starts','slip')}
                with np.load(raw(190,s,m,sp)) as refdata:
                    for k,v in w.items():np.testing.assert_array_equal(v,refdata[k])
                write(path,seed=s,method=m,eval_seed=evaluation_seed(190),split=sp,protocol=digest(PROTOCOL),
                      reward=r,success=y,length=l,seconds=time.monotonic()-tic,**w)
                note(path.name,r.sum(1).mean())
            del run_eval
        del ag,params
        gc.collect()
if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:run(int(sys.argv[1])%100)
