"""E232 registration and shared Alchemy controls. Importing never starts a backend."""
from itertools import product
import hashlib
import sys
import time
import numpy as np
from parity_spec import REPO,ROOT,METHODS,raw,modeldir,out,write,digest
from matched_spec import anchor,read
from success_spec import guard as check_source

I=232
D=out(I)
PROTOCOL=REPO/'research/protocols/20261221_alchemy_factorial.md'
SEEDS=(52,53,54)
SPLITS=('ID','OOD')
FIT=('NullAux','Null','Aux')
REF=(*METHODS,'Replay','Zero')
ALL=REF+FIT
LABEL='Alchemy latent training controls'

def guard():
    check_source(209)
    c=read(D/'manifest.json')
    assert c['protocol']==digest(PROTOCOL)==digest(D/'registered.md')
    assert c['methods']==list(ALL) and c['seeds']==list(SEEDS)
    return c

def proof(s):
    old=modeldir(209,s)
    ref=read(old/'FM.order')
    assert ref==read(old/'Replay.order') and ref['unique']==12800
    for f,h in ref['source'].items():assert digest(old/f)==h
    for name in ('FM','Replay'):
        assert read(old/(name+'.coverage'))['assignment']==ref['ordered']
    return ref

def control(m,s,sp):
    if m!='Zero':return anchor(231,s,m,sp)
    path=raw(231,s,m,sp)
    assert digest(path)==read(out(231)/'check.json')['sha256'][path.name]
    with np.load(path) as f:return dict(f)

def register():
    assert not D.exists()
    checks={s:proof(s) for s in SEEDS}
    assert len({v['ordered'] for v in checks.values()})==3
    D.mkdir()
    (D/'registered.md').write_bytes(PROTOCOL.read_bytes())
    for s in SEEDS:modeldir(I,s).mkdir(parents=True)
    write(D/'manifest.json',experiment_id='E232',task='SymbolicAlchemy',reference=209,baseline='NullAux',
          primary='ID FM - NullAux',comparison_suite=LABEL,comparison_variable='conditioning and auxiliary loss',
          seeds=SEEDS,eval_seed=2026124209,methods=ALL,attempt=1,reused=REF,fresh=FIT,threshold=5,
          trials_per_split=128,K=10,H=20,splits=SPLITS,retained_history=True,protocol=digest(PROTOCOL),
          updates=4000,batch_size=64,labels=12800,training_budget='4000 x 64, E209 shared pool, 0 new labels',
          tags=['paired-eval','student-replay','latent-ablation','Alchemy'],sources=checks,
          expected_split_files=66,template='verdict, factor contrasts, controls, all episodes, per seed, W&B',
          trigger='factorial232_report.py after 66 files and provenance checks')
    c=guard()
    with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
        f.write(f'\n- E232 Alchemy FM training path · [Registration](../runs/track_a_1215/families_1218/reports/E232/manifest.json) · [Design](protocols/{PROTOCOL.name}) · 52–54, 2026124209, 128 each, K10 H20. 8 existing and 3 new conditions; [heuristic] Zero is evaluation only, and the Null family sets z to 0 in training and evaluation.\n')
    for m,s,sp in product(REF,SEEDS,SPLITS):
        x=control(m,s,sp)
        assert x['method']==m and x['eval_seed']==c['eval_seed'] and x['seed']==s and x['split']==sp
        write(raw(I,s,m,sp),**dict(x,protocol=c['protocol'],reused=231 if m=='Zero' else 209))

class ReplayOrder:
    full=replay=True
    cache_online=False
    protocol=PROTOCOL
    check=staticmethod(guard)
    def __init__(self,g,s):
        from intervention_run import schedule
        self.folder=modeldir(I,s)
        self.inputs=modeldir(209,s)
        self.batches=schedule(g,s)[3].reshape(10,400,64)
        ref=proof(s)
        assert guard()['sources'][str(s)]==ref
        assert hashlib.sha256(self.batches.tobytes()).hexdigest()==ref['ordered']
        assert np.all(np.bincount(self.batches.ravel(),minlength=12800)==20)
        for k in range(10):
            with np.load(self.inputs/f'stage{k}.npz') as f:
                x,q,y,z,t=[f[str(u)] for u in range(5)]
                ids=np.random.default_rng([s,177,k]).permutation(g.ntrain)[:64]
                np.testing.assert_array_equal(z,g.target()[ids])
                np.testing.assert_array_equal(x[np.arange(1280)//20,t,:41],q)
                assert (t//20==k).all()

def agent(g,m):
    import jax.numpy as j
    from parity_run import Matched
    from official_env import mask
    class NoLoss:
        # Request the z projection in the policy initializer without a trainable estimator.
        def init(self,*args,**kw):return {}
        def apply(self,*args,**kw):return j.float32(0)
    class Fixed(Matched):
        def logits(self,p,mem,valid,q,rng):
            z=j.zeros((len(q),1,self.d),j.float32)
            a=self.policy.apply(p['policy'],mem,valid,q,z)
            return j.where(mask(q),a,-1e9),z
    assert m in FIT
    a=(Matched if m=='Aux' else Fixed)(g,'FM')
    if m=='Aux':a.aux=True
    if m=='Null':a.est=NoLoss()
    return a

def run(s,m):
    import jax
    from success_train import task
    from parity_run import train
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    assert s in SEEDS and m in FIT
    c=guard()
    g=task(209,s)
    ag=agent(g,m)
    order=ReplayOrder(g,s)
    par=train(g,177,s,m,ag,order)
    cov=read(order.folder/(m+'.coverage'))
    assert cov['assignment']==proof(s)['ordered'] and cov['labels']==12800
    assert ('MultiHeadDotProductAttention_0' in par['policy']['params'])==(m!='Aux')
    assert bool(par['est'])==(m!='Null')
    r=read(order.folder/(m+'.json'))['rows']
    assert all((v['train/context_loss']>0)==(m!='Null') for v in r)
    roll=g.make_roll(ag,False)
    for sp in SPLITS:
        guard()
        path=raw(I,s,m,sp)
        if path.exists():continue
        start=time.monotonic()
        rewards,_,y,l=roll(par,sp,np.arange(128),10,0,c['eval_seed'])
        w={k:g.sets[sp][k] for k in ('world','source','pots','stones')}
        ref=control('FM',s,sp)
        for key,v in w.items():np.testing.assert_array_equal(v,ref[key])
        write(path,seed=s,method=m,split=sp,eval_seed=c['eval_seed'],protocol=c['protocol'],
            reward=rewards,success=y,length=l,seconds=time.monotonic()-start,**w,**g.extra)
        print(path.name,'saved',flush=True)

def queued(pids):
    from parity_queue import busy
    guard()
    live=[];blocked=[];items=[]
    for j,m in enumerate(FIT,1):
        for s in SEEDS:
            if all(raw(I,s,m,sp).exists() for sp in SPLITS):continue
            tag=f'E232-{100*j+s}'
            state=busy(tag,pids)
            if state=='pending':items.append((0,0,(0,0,0),tag,I,'factorial',m))
            elif state=='running':live.append(tag)
            else:blocked.append(tag)
    n=sum(raw(I,s,m,sp).exists() for m,s,sp in product(FIT,SEEDS,SPLITS))
    (D/'status.txt').write_text(f'{time.strftime("%F %T %Z")} eval splits {n}/18, running {live}, issues {blocked}, pending {len(items)}\n')
    return ([] if live or blocked else items[:1]),len(live),18-n

if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:
        assert sys.argv[2:4]==['232','factorial']
        run(int(sys.argv[1])%100,sys.argv[4])
