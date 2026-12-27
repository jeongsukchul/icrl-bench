"""Frozen checkpoint transfer, fixed first-episode boundary. No training."""
import os,sys,time,json,itertools
import numpy as np
from cross_recheck import REPO,ROOT,raw,out,digest,modeldir,training,write,SPLITS,bank,TASK
from cross_success import stamp
P=REPO/'studies/families'
PLAN=REPO/'research/protocols/20261221_fixed_handoff.md'
BASE=dict(enumerate((190,209,189,178,179,191,180,181),242))
ARMS=('ASTEROID','DPT','FM')
RULE='[mixed · includes heuristic] [heuristic] At the end of the first evaluation episode, swap once to the model of another training seed of the same method. The keep group has no switch.'
def model(i,m):return 210 if (i,m)==(242,'FM') else BASE[i]
def read(f):return json.loads(f.read_text())
def pairs(c):return itertools.product(c['seeds'],c['seeds'],SPLITS)
def path(i,m,s,t,sp):return raw(i,s,m+'To'+str(t),sp)
def paused(i):
    return (REPO/'research/PAUSE_AUTONOMY').exists() or any((d/f).exists() for d in (REPO,ROOT,ROOT.parent,out(i),ROOT.parent/'transfer_interventions_1217') for f in ('STOP','PAUSE'))
def guard(i):
    if paused(i):raise SystemExit(8)
    d=out(i)
    c=read(d/'manifest.json')
    assert c['protocol']==digest(PLAN)==digest(d/'registered.md') and c['experiment_id']==f'E{i}'
    for k,v in c['files'].items():assert digest(REPO/k)==v,k
    return c
def register(i):
    d=out(i)
    if (d/'manifest.json').exists():return guard(i)
    e=BASE[i]
    name,n,k,h=TASK[177 if e==209 else e][:4]
    ss=[52,53,54] if i==243 else [42,43,44]
    if i==242:n=2048
    d.mkdir(exist_ok=False)
    (d/'registered.md').write_bytes(PLAN.read_bytes())
    files=[P/q for q in ('fixed_trial.py','suite_run.py','prefix_world.py','parity_run.py','prefix_model.py','parity_world.py','official_env.py','prefix_physics.py')]
    for m,s in itertools.product(ARMS,ss):
        j=model(i,m)
        w=modeldir(j,s)/(m+'.msgpack')
        meta=read(w.with_suffix('.json'))
        assert digest(w)==meta['sha'] and meta['protocol']==digest(training(j))
        files.extend((w,w.with_suffix('.json'),training(j)))
    for sp in SPLITS:
        if i in (242,243):data=bank(226 if i==242 else 225,sp)
        else:
            f=raw(e,ss[0],ARMS[0],sp)
            assert digest(f)==read(out(e)/'check.json')['sha256'][f.name]
            with np.load(f) as x:data={q:x[q] for q in ('world','keys','starts','budget') if q in x}
        assert len(data['world'])==n
        f=d/(sp+'.npz');write(f,**data);files.append(f)
    write(d/'manifest.json',experiment_id=f'E{i}',baseline=ARMS[0],comparison_suite=name+' fixed transfer',
          comparison_variable='recipient seed after one episode',source={m:model(i,m) for m in ARMS},
          methods=ARMS,seeds=ss,eval_seed=2026130000+i,splits=SPLITS,trials_per_split=n,K=k,H=h,
          retained_history=True,attempts=1,training_budget='frozen, 0 labels and updates',heuristic=RULE,
          tags=['paired-eval','seed-transfer','fixed-prefix','frozen'],protocol=digest(PLAN),
          files={str(f.relative_to(REPO)):digest(f) for f in files},gpu='A6000' if i<=244 else 'V100',
          expected=54,template='verdict, controls, paired differences, seeds, ID/OOD, episodes, W&B',
          primary='OOD 2nd success ASTEROID same minus switched',trigger='fixed_report.py after 54 validated arrays')
    with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
        print(f'\n- E{i} {name} [Design](protocols/{PLAN.name}) · [Registration](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · {RULE}',file=f)
    return guard(i)
def run(i,m):
    c=guard(i)
    assert m in ARMS
    from suite_run import make, Replay,Capture,load_model,host_roll,verify_lake
    from prefix_world import Game
    import jax,jax.numpy as j
    assert len(jax.devices())==1 and jax.default_backend()=='gpu' and c['gpu'] in jax.devices()[0].device_kind
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    class Fixed(Replay):
        def init(self,n):
            mem,_,tick=super().init(n)
            return mem,j.zeros(n,j.int32),tick
    n,k,h,es,ss=(c[a] for a in ('trials_per_split','K','H','eval_seed','seeds'))
    if i in (242,244):
        g=Game.__new__(Game)
        g.e,g.d,g.a=(88,64,4) if i==242 else (81,4,2)
        g.k,g.h,g.n,g.paper,g.sets=k,h,n,False,{}
    elif i==243:
        from official_env import Alchemy
        g=Alchemy.__new__(Alchemy);g.sets={}
    else:g=make(BASE[i],ss[0])
    assert (g.n,g.k,g.h)==(n,k,h)
    worlds={}
    for sp in SPLITS:
        with np.load(out(i)/(sp+'.npz')) as f:w=worlds[sp]=dict(f)
        if i<=244:g.sets[sp]=w
        else:
            for a in w:np.testing.assert_array_equal(w[a],g.sets[sp][a])
    e=model(i,m)
    params={s:load_model(modeldir(e,s)/(m+'.msgpack'),training(e)) for s in ss}
    host=i in (248,249)
    def build(cls):return host_roll(g,cls(g,m)) if host else g.make_roll(cls(g,m),False)
    rolls=[build(cls) for cls in (Capture,Fixed)]
    batch={242:256,247:64}.get(i,128)
    for s,sp in itertools.product(ss,SPLITS):
        for t in (s,*(v for v in ss if v!=s)):
            if paused(i):raise SystemExit(8)
            dst=path(i,m,s,t,sp)
            if dst.exists():
                with np.load(dst) as x:assert x['protocol']==c['protocol'] and x['uuid']==uuid
                continue
            start=time.monotonic()
            roll=rolls[t!=s]
            if t!=s:
                with np.load(path(i,m,s,s,sp)) as f:ref=dict(f)
                actions=ref['actions']
            if host:
                dummy=dict(reward=np.zeros((n,k)),success=np.zeros((n,k),bool),length=np.full((n,k),h))
                result=roll(params[t] if s==t else (params[t],j.asarray(actions)),sp,es,dummy)
            else:
                blocks=[]
                for u in range(0,n,batch):
                    ix=np.arange(u,min(n,u+batch))
                    par=params[t] if s==t else (params[t],actions[ix])
                    blocks.append(roll(par,sp,ix,k,0,es+u))
                result=map(np.concatenate,zip(*blocks))
            r,cost,y,l,a,tok=result
            assert r.shape==(n,k) and all(np.isfinite(v).all() for v in (r,cost,y,l,a,tok))
            if i==242:verify_lake(worlds[sp],sp,a,r,l)
            vals=dict(reward=r,success=y,length=l,actions=a[:,0],stamp=stamp(tok[:,0]))
            if 'budget' in worlds[sp]:vals.update(cost=cost,budget=worlds[sp]['budget'])
            if t!=s:
                for key,v in vals.items():
                    np.testing.assert_array_equal(v[:,0] if key in ('reward','success','cost','length') else v,
                        ref[key][:,0] if key in ('reward','success','cost','length') else ref[key],err_msg=key)
            write(dst,**vals,world=worlds[sp]['world'],seed=s,recipient=t,method=m,eval_seed=es,split=sp,
                  protocol=c['protocol'],uuid=uuid,seconds=time.monotonic()-start)
            print(time.strftime('%T'),dst.name,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='register':
        for i in BASE:print(i,register(i)['comparison_suite'])
    else:run(int(sys.argv[2]),sys.argv[3])
