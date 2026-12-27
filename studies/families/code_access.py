"""E254–255. Frozen policy task-code intervention."""
from fixed_trial import REPO,ROOT,P,read,digest,raw,path,write,training,modeldir,out,paused,SPLITS
import sys,os,time,itertools
import numpy as np
PLAN=REPO/'research/protocols/20261222_code_access.md'
FROM={254:(247,191),255:(243,209)}
NEW=('Truth','Wrong')
REF=('FM','DPT','ASTEROID')
RULE='[ground-truth reference] Truth is the correct code at all times. Wrong [mixed · includes heuristic] [heuristic] cyclically substitutes the code of the next world within the split at evaluation. The XLand public goal can also differ. Neither is deployable.'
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
    files=[P/q for q in ('code_access.py','access_report.py','access_dispatch.py','access_a6000.sh','parity_run.py','prefix_world.py','prefix_model.py','official_env.py','parity_world.py','prefix_run.py')]
    for s in c['seeds']:
        f=modeldir(e,s)/'FM.msgpack'
        files.extend([f,f.with_suffix('.json'),training(e)])
        if i==254:files.append(REPO/f'runs/xland_z64/teacher/{s}/policy-920.msgpack')
    if i==255:files.append(out(177)/'train.npz')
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
    write(d/'manifest.json',**fields,experiment_id=f'E{i}',baseline='FM',comparison_suite=c['comparison_suite'].split()[0]+' latent access',
          comparison_variable='fixed policy code source',methods=NEW+REF,source_experiment=e,control_experiment=old,
          attempts=1,training_budget='frozen, 0 updates',
          heuristic=RULE,protocol=digest(PLAN),files={str(f.relative_to(REPO)):digest(f) for f in files},
          tags=['oracle','paired-eval','code-access'],expected=30,template='verdict, controls, ID/OOD per seed and episode, paired differences, W&B',
          primary='OOD cumulative Return Truth minus FM',threshold=.2 if i==254 else 5.,trigger='access_report.py after 30 arrays')
    with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as stream:
        print(f'\n- E{i} {c["comparison_suite"].split()[0]} [design](protocols/{PLAN.name}) · [registration](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · {RULE}',file=stream)
    return validate(i)
def worker(i,s):
    c=validate(i)
    from parity_run import Matched
    from prefix_run import load_model
    import jax
    assert s in c['seeds'] and len(jax.devices())==1 and jax.default_backend()=='gpu' and c['gpu'] in jax.devices()[0].device_kind
    old,e=FROM[i]
    if i==254:
        from parity_world import make
        g=make(e,s)
    else:
        from official_env import Alchemy
        g=Alchemy.__new__(Alchemy);g.sets={};g.s=s
        with np.load(out(177)/'train.npz') as f:g.sets['train']={q:f[q] for q in f if q!='level'}
    for sp in SPLITS:
        with np.load(out(old)/(sp+'.npz')) as f:
            if i==254:
                for field in f:np.testing.assert_array_equal(f[field],g.sets[sp][field])
            else:g.sets[sp]=dict(f)
        assert not set(map(bytes,np.ascontiguousarray(g.sets['train']['world']).reshape(g.ntrain,-1))) & set(map(bytes,g.sets[sp]['world'].reshape(g.n,-1)))
    assert (g.k,g.h,g.n)==(c['K'],c['H'],128)
    p=load_model(modeldir(e,s)/'FM.msgpack',training(e))
    batch=64 if i==254 else 128
    import jax.numpy as j
    class Forced(Matched):
        cross_tape=True
        def logits(self,p,mem,mask,q,rng):
            z=p['injected'][:,None,:]
            logits=self.policy.apply(p['policy'],mem,mask,q,z)
            if self.alchemy:
                from official_env import mask as legal
                logits=j.where(legal(q),logits,-1e9)
            return logits,z
    roll=g.make_roll(Forced(g,'FM'),False)
    for sp in SPLITS:
        world=g.sets[sp]['world']
        if i==254:
            from icrl_bench.learners.ppo.xland import Context
            rs=g.rules[sp]
            z=np.asarray(Context(64).apply({'params':g.expert['context']},rs.goal,rs.rules))
        else:z=world.astype(np.float32)
        assert z.shape==(128,g.d) and np.isfinite(z).all()
        for m in NEW:
            if paused(i):raise SystemExit(8)
            dst=raw(i,s,m,sp)
            if dst.exists() and dst.with_suffix('.sha').exists():
                assert dst.with_suffix('.sha').read_text()==digest(dst)
                continue
            start=time.monotonic()
            ids=(np.arange(g.n)+int(m=='Wrong'))%g.n
            blocks=[]
            for u in range(0,g.n,batch):
                ix=np.arange(u,u+batch)
                blocks.append(roll(dict(p,injected=z[ids[ix]]),sp,ix,g.k,0,c['eval_seed']+u))
            r,_,y,l,a,tok=map(np.concatenate,zip(*blocks))
            assert r.shape==(128,g.k) and all(np.isfinite(x).all() for x in (r,y,l,a,tok))
            assert (a>=0).all() and (a<g.a).all()
            write(dst,reward=r,success=y,length=l,code=z[ids],indices=ids,world=world,method=m,seed=s,split=sp,
                  eval_seed=c['eval_seed'],protocol=c['protocol'],uuid=os.environ['CUDA_VISIBLE_DEVICES'],seconds=time.monotonic()-start)
            dst.with_suffix('.sha').write_text(digest(dst))
            print(time.strftime('%T'),dst.name,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='register':
        for i in FROM:print(i,register(i)['comparison_suite'])
    else:worker(int(sys.argv[2]),int(sys.argv[1]))
