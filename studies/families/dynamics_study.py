"""E252–253. Frozen policy reranking by next-observation reconstruction."""
from fixed_trial import REPO,ROOT,P,read,digest,raw,path,write,training,modeldir,out,paused,SPLITS
import sys,os,time,itertools
import numpy as np
PLAN=REPO/'research/protocols/20261221_latent_dynamics.md'
FROM={252:(247,191),253:(243,209)}
NEW=('First','Dynamics','Shuffle')
REF=('DPT','ASTEROID')
RULE='[mixed · includes heuristic] [heuristic] At inference, among 8 FM candidates First uses the first candidate; Dynamics and Shuffle use the candidate with the smallest cumulative prediction error on previous transitions. Ties go to the earlier candidate. Shuffle only rotates the training code linkage.'
def validate(i):
    if paused(i):raise SystemExit(8)
    c=read(out(i)/'manifest.json')
    assert c['experiment_id']==f'E{i}' and c['protocol']==digest(PLAN)==digest(out(i)/'registered.md')
    for name,h in c['files'].items():assert digest(REPO/name)==h,name
    return c
def register(i):
    from fixed_trial import guard
    if (out(i)/'manifest.json').exists():return validate(i)
    old,e=FROM[i]
    c=guard(old)
    d=out(i);d.mkdir(exist_ok=False)
    (d/'registered.md').write_bytes(PLAN.read_bytes())
    files=[P/q for q in ('dynamics_study.py','dynamics_model.py','parity_run.py','prefix_world.py','prefix_model.py','official_env.py','parity_world.py','prefix_run.py')]
    for s in c['seeds']:
        f=modeldir(e,s)/'FM.msgpack'
        files.extend([f,f.with_suffix('.json'),training(e)])
        if i==252:files.append(REPO/f'runs/xland_z64/teacher/{s}/policy-920.msgpack')
    if i==253:files.append(out(177)/'train.npz')
    sources=read(out(old)/'check.json')['sha256']
    for sp in SPLITS:
        files.append(out(old)/(sp+'.npz'))
        for s,m in itertools.product(c['seeds'],REF):
            ref=path(old,m,s,s,sp)
            assert sources[ref.name]==digest(ref)
            with np.load(ref) as data:
                assert data['seed']==s and data['recipient']==s and data['method']==m and data['eval_seed']==c['eval_seed']
                write(raw(i,s,m,sp),**{k:data[k] for k in ('world','reward','success','length','method','seed','eval_seed','split')},source=digest(ref),protocol=digest(PLAN))
    fields={k:c[k] for k in ('K','H','eval_seed','trials_per_split','seeds','splits','gpu','retained_history')}
    write(d/'manifest.json',**fields,experiment_id=f'E{i}',baseline='First',comparison_suite=c['comparison_suite'].split()[0]+' latent dynamics',
          comparison_variable='context-conditioned dynamics reranking',methods=NEW+REF,source_experiment=e,control_experiment=old,
          attempts=1,training_budget='224 train + 32 validation, 3000 x 512 per dynamics model, frozen policy',
          heuristic=RULE,protocol=digest(PLAN),files={str(f.relative_to(REPO)):digest(f) for f in files},
          tags=['dynamics','paired-eval','eight-candidates'],expected=30,template='verdict, controls, ID/OOD per seed and episode, paired differences, W&B',
          primary='OOD cumulative Return Dynamics minus First',threshold=.2 if i==252 else 5.,trigger='dynamics_report.py after 30 arrays and six model checks')
    with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as stream:
        print(f'\n- E{i} {c["comparison_suite"].split()[0]} [Design](protocols/{PLAN.name}) · [Registration](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · {RULE}',file=stream)
    return validate(i)
def worker(i,s):
    c=validate(i)
    from dynamics_model import collect,fit,Ranker
    from prefix_run import load_model
    import jax
    assert s in c['seeds'] and len(jax.devices())==1 and jax.default_backend()=='gpu' and c['gpu'] in jax.devices()[0].device_kind
    old,e=FROM[i]
    if i==252:
        from parity_world import make
        g=make(e,s)
    else:
        from official_env import Alchemy
        g=Alchemy.__new__(Alchemy);g.sets={};g.s=s
        with np.load(out(177)/'train.npz') as f:g.sets['train']={q:f[q] for q in f if q!='level'}
    for sp in SPLITS:
        with np.load(out(old)/(sp+'.npz')) as f:
            if i==252:
                for field in f:np.testing.assert_array_equal(f[field],g.sets[sp][field])
            else:g.sets[sp]=dict(f)
        assert not set(map(bytes,np.ascontiguousarray(g.sets['train']['world']).reshape(g.ntrain,-1))) & set(map(bytes,g.sets[sp]['world'].reshape(g.n,-1)))
    assert (g.k,g.h,g.n)==(c['K'],c['H'],128)
    p=load_model(modeldir(e,s)/'FM.msgpack',training(e))
    batch=64 if i==252 else 128
    folder=modeldir(i,s);folder.mkdir(exist_ok=True,parents=True)
    params={}
    pool=None
    for tag in NEW[1:]:
        f=folder/(tag+'.msgpack')
        if not f.with_suffix('.json').exists():
            if pool is None:pool=collect(g,batch)
            fit(g,pool,tag,f,PLAN,i)
        restored=load_model(f,PLAN)
        assert set(restored)=={"0","1"}
        params[tag]=(restored["0"],restored["1"])
    run=g.make_roll(Ranker(g),False)
    for m,sp in itertools.product(NEW,SPLITS):
        if paused(i):raise SystemExit(8)
        dst=raw(i,s,m,sp)
        if dst.exists():
            assert dst.with_suffix('.sha').read_text()==digest(dst)
            continue
        tic=time.monotonic()
        args=p,params.get(m,params['Dynamics']),np.int32(m!='First')
        blocks=[run(args,sp,np.arange(u,u+batch),g.k,0,c['eval_seed']+u) for u in range(0,g.n,batch)]
        r,_,y,l,a,tok=map(np.concatenate,zip(*blocks))
        assert all(np.isfinite(x).all() for x in (r,y,l,a,tok))
        assert r.shape==(128,g.k)
        assert (a>=0).all() and (a<g.a).all()
        if m!='First':
            with np.load(raw(i,s,'First',sp)) as b:np.testing.assert_array_equal(a[:,0,0],b['initial'])
        write(dst,reward=r,success=y,length=l,initial=a[:,0,0],world=g.sets[sp]['world'],method=m,seed=s,split=sp,
              eval_seed=c['eval_seed'],protocol=c['protocol'],uuid=os.environ['CUDA_VISIBLE_DEVICES'],seconds=time.monotonic()-tic)
        dst.with_suffix('.sha').write_text(digest(dst))
        print(time.strftime('%T'),dst.name,round(time.monotonic()-tic,1),'s',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='register':
        for i in FROM:print(i,register(i)['comparison_suite'])
    else:worker(int(sys.argv[2]),int(sys.argv[1]))
