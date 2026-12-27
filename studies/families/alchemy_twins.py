"""E294. Paired first-trial observations and independent closed-loop continuations."""
import fcntl,itertools,os,sys,time,json,subprocess as sub,traceback
from pathlib import Path
import numpy as np
from fixed_trial import REPO,ROOT,P,out,modeldir,training,digest,read,raw,paused,write,SPLITS
D=out(294)
PLAN=REPO/'research/protocols/20261222_alchemy_twins.md'
SS=(52,53,54)
BASE=('DPT','ASTEROID','Replay','Point','Gaussian','GMM4','FM')
ARMS=BASE+tuple(m+'Swap' for m in BASE)+('FMZSwap','FMReadSwap')
ES=2026360294
BS=2026460294
B=256
PAIR=np.arange(B)^1
PROBE=np.array([2+13*(t%3)+t for t in range(12)]+[0]*8,np.int32)
def dst(s,m,sp):return raw(294,s,m,sp)
def log(msg):
    line=time.strftime('%F %T KST | E294 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def guard(full=False):
    if paused(294):raise SystemExit(8)
    if full:
        cfg=read(D/'manifest.json')
        assert digest(PLAN)==digest(D/'registered.md')==cfg['protocol']
        assert cfg==json.loads(json.dumps(meta()))
def previous():
    return [out(177)/'train.npz']+[out(i)/(sp+'.npz') for i in (177,243) for sp in SPLITS]
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),training(209),*previous(),v/'types/stones_and_potions.py',v/'symbolic_alchemy.py']
    files+=[P/(k+'.py') for k in ('official_env','official_bank','prefix_run','prefix_model','parity_run','fixed_trial','shape_publish')]
    files+=[P/'device.sh',P/'commit_gpu.sh']
    for s,m in itertools.product(SS,BASE):
        p=modeldir(209,s)/(m+'.msgpack')
        info=read(p.with_suffix('.json'))
        assert digest(p)==info['sha'] and info['protocol']==digest(training(209))
        files.extend([p,p.with_suffix('.json')])
    return dict(experiment_id='E294',comparison_suite='alchemy_twins',comparison_variable='first_trial_memory',
        baseline='FMZSwap',methods=ARMS,seeds=SS,eval_seed=[ES,ES+1],bootstrap_seed=BS,protocol=digest(PLAN),
        world_starts=[2026160294,2026260294],attempt=1,K=10,H=20,retained_history=True,trials_per_split=B,
        training_budget='frozen E209, 0 updates',gpu='local V100',expected=96,threshold=4.5,
        evaluation_protocol='paired opposite signs, shared 20 probe commands then 180 free decisions',
        primary='OOD FM minus FMZSwap cumulative return',tags=['icrl-comparison','alchemy_twins','E294'],
        trigger='96 arrays plus replay and world checks',template='paired differences, full curves, raw hashes, W&B',
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def seen():
    a=set()
    for p in previous():
        with np.load(p) as z:a.update(map(tuple,z['world']))
    return a
def bank(sp):
    with np.load(D/(sp+'.npz')) as f:return dict(f)
def prepare():
    from official_bank import native,tables,al
    orig=al.graph_distr
    cs=al.possible_constraints()
    dist=orig(cs)
    al.possible_constraints=lambda:cs
    al.graph_distr=lambda x:dist if x is cs else orig(x)
    used=seen()
    for j,sp in enumerate(SPLITS):
        f=D/(sp+'.npz')
        if not f.exists():
            start=2026160294+100000*j
            level='rotation_and_'+('random_bottleneck' if j==0 else 'bottleneck3')
            rows=[]
            for seed in range(start,start+10000):
                guard()
                r=tables(native(level,seed))
                r['source']=np.int64(seed)
                z=r['world'].copy()
                z[:9]*=-1
                arr=r['moves'][:,np.arange(6)^1]
                z[21:]=(arr!=np.arange(8)[:,None]).flatten()
                if tuple(z) in used or tuple(r['world']) in used:continue
                used.update([tuple(z),tuple(r['world'])])
                rows.extend([r,dict(r,world=z,moves=arr)])
                if len(rows)%64==0:log(f'{sp} {len(rows)}/{B} worlds')
                if len(rows)==B:break
            assert len(rows)==B
            write(f,**{k:np.stack([w[k] for w in rows]) for k in rows[0]})
        else:used.update(map(tuple,bank(sp)['world']))
    audit_banks()
def audit_banks():
    used=seen()
    hashes={}
    for sp in SPLITS:
        w=bank(sp)
        hashes[sp]=digest(D/(sp+'.npz'))
        for k in ('obs','pots','stones','source','pay'):np.testing.assert_array_equal(w[k],w[k][PAIR])
        assert len(np.unique(w['source']))==128
        z=w['world']
        assert z.shape==(B,69) and len(set(map(tuple,z)))==B and used.isdisjoint(map(tuple,z))
        used.update(map(tuple,z))
        np.testing.assert_array_equal(z[:,:9],-z[PAIR,:9])
        np.testing.assert_array_equal(z[:,9:21],z[PAIR,9:21])
        np.testing.assert_array_equal(w['moves'],w['moves'][PAIR][:,:,np.arange(6)^1])
        np.testing.assert_array_equal(z[:,21:],(w['moves']!=np.arange(8)[None,:,None]).reshape(B,-1))
        probe(w)
    if (D/'banks.json').exists():assert hashes==read(D/'banks.json')
    else:write(D/'banks.json',**hashes)
def probe(w):
    row=np.arange(B)
    x=w['stones'][:,0].copy()
    tok=np.zeros((B,20,83),np.float32)
    for t,a in enumerate(PROBE):
        tok[:,t,:15]=w['obs'][row[:,None],x].reshape(B,15)
        used=np.arange(12)<t
        tok[:,t,15:39:2]=np.where(used,1,w['pots'][:,0].astype('f')*np.float32(1/3)-1)
        tok[:,t,16:39:2]=used
        tok[:,t,40]=t/20
        tok[:,t,41+a]=1
        tok[:,t,81]=t==19
        if a:
            h,c=divmod(int(a)-1,13)
            assert c-1==t
            x[:,h]=w['moves'][row,x[:,h],w['pots'][:,0,t]]
    np.testing.assert_array_equal(tok[:,0],tok[PAIR,0])
    np.testing.assert_array_equal(tok[:,:,15:],tok[PAIR,:,15:])
    return tok
def runner(kind):
    import jax,jax.numpy as j
    from prefix_model import Policy,Estimator,encode
    from parity_run import Mixture
    from official_env import mask,step,query,start
    est=Mixture(69) if kind=='GMM4' else Estimator(kind,69) if kind in ('FM','Gaussian','Point') else None
    @jax.jit
    def run(p,w,tok,seed,mode):
        first=encode(p['polmem'],tok)
        alt=first[j.arange(B)^1]
        mem=j.zeros((B,200,32)).at[:,:20].set(j.where((mode&1)>0,alt,first))
        pref=j.where((mode&2)>0,alt,first)
        def trial(mem,k):
            def body(c,t):
                state,h=c
                q=query(w,state,k,t)
                ix=k*20+t
                valid=j.broadcast_to(j.arange(200)<ix,(B,200))
                r,a=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed),ix))
                if est is None:z=j.zeros((B,0,1))
                else:
                    args={} if kind=='GMM4' else dict(noise=jax.random.normal(r,(B,1,69)))
                    z=est.apply(p['est'],h.at[:,:20].set(pref),valid,r,**args)
                logits=Policy(40,False).apply(p['policy'],h,valid,q,z)
                act=jax.random.categorical(a,j.where(mask(q),logits,-1e9))
                nxt,reward=step(w,state,k,act)
                tr=j.concatenate([q,jax.nn.one_hot(act,40),j.full((B,1),t==19),reward[:,None]/15],1)
                return (nxt,h.at[:,ix].set(encode(p['polmem'],tr))),(act,reward)
            (_,mem),vals=jax.lax.scan(body,(start(w,k),mem),j.arange(20))
            return mem,vals
        return jax.lax.scan(trial,mem,j.arange(1,10))[1]
    return run

def worker(s):
    guard(True)
    import jax
    from prefix_run import load_model
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    assert s in SS and uuid.startswith('GPU-') and len(jax.devices())==1
    assert jax.default_backend()=='gpu' and 'V100' in jax.devices()[0].device_kind
    audit_banks()
    for m in BASE:
        names=[m,m+'Swap']+(['FMZSwap','FMReadSwap'] if m=='FM' else [])
        if all(dst(s,u,sp).exists() for u,sp in itertools.product(names,SPLITS)):continue
        run=runner(m)
        par=load_model(modeldir(209,s)/(m+'.msgpack'),training(209))
        for n,sp in enumerate(SPLITS):
            w=bank(sp)
            obs=probe(w)
            fields={k:v for k,v in w.items() if k in ('obs','stones','pots','pay','moves')}
            for u in names:
                guard()
                f=dst(s,u,sp)
                if f.exists():continue
                mode=0 if u==m else 2 if u=='FMZSwap' else 1 if u=='FMReadSwap' else 3
                a,r=(np.asarray(v).transpose(2,0,1) for v in run(par,fields,obs,ES+n,mode))
                a=np.concatenate([np.broadcast_to(PROBE,(B,1,20)),a],1)
                r=np.pad(r,((0,0),(1,0),(0,0)))
                data=dict(seed=s,method=u,split=sp,eval_seed=ES+n,world=w['world'],protocol=digest(PLAN),
                          bank=digest(D/(sp+'.npz')),uuid=uuid,action=a,step_reward=r,reward=r.sum(2))
                replay(data,w,s,u,sp)
                write(f,**data)
                log(f'{s} {sp} {u} replay checked')
def replay(v,w,s,u,sp):
    assert (v['seed'],v['method'],v['split'],v['eval_seed'])==(s,u,sp,ES+SPLITS.index(sp))
    assert v['protocol']==digest(PLAN) and v['bank']==digest(D/(sp+'.npz'))
    np.testing.assert_array_equal(v['world'],w['world'])
    a=v['action']
    assert a.shape==(B,10,20) and np.isin(a,np.arange(40)).all()
    assert (a[:,0]==PROBE).all()
    x=w['stones'].copy()
    pots=w['pots'].copy()
    reward=np.zeros(a.shape,int)
    for t in range(20):
        i,k=np.where(a[:,:,t]>0)
        h,c=np.divmod(a[i,k,t]-1,13)
        stone=x[i,k,h]
        assert (stone<8).all()
        d=c>0
        col=pots[i[d],k[d],c[d]-1]
        assert (col>=0).all()
        x[i[d],k[d],h[d]]=w['moves'][i[d],stone[d],col]
        pots[i[d],k[d],c[d]-1]=-1
        x[i[~d],k[~d],h[~d]]=8
        reward[i[~d],k[~d],t]=w['pay'][i[~d],stone[~d]]
    np.testing.assert_array_equal(reward,v['step_reward'])
    np.testing.assert_array_equal(reward.sum(2),v['reward'])

def dispatch():
    from main_dispatch import inventory
    waiting=list(SS)
    active={}
    reason=[]
    while waiting or active:
        for gpu,(s,proc) in list(active.items()):
            rc=proc.poll()
            if rc is None:continue
            del active[gpu]
            if rc==8:waiting.append(s)
            elif rc:reason.append((s,rc))
            else:log(f's{s} finished')
        if paused(294):
            if not active:raise SystemExit(8)
        elif waiting and not reason:
            for gpu in inventory('V100'):
                if gpu in active:continue
                s=waiting.pop(0)
                with (ROOT/'logs'/f'E294-{s}.log').open('a') as f:
                    proc=sub.Popen(['bash',str(P/'commit_gpu.sh'),gpu,f'E294-{s}',Path(__file__).name],stdout=f,stderr=sub.STDOUT)
                active[gpu]=(s,proc)
                log(f's{s} device {gpu} requested, lock and process checks pending')
                if not waiting:break
        if reason and not active:raise RuntimeError(reason)
        if waiting or active:time.sleep(6)
def stats_for(a,ix):
    assert a.shape==(3,B,10)
    cumulative=a.sum(-1)
    means=cumulative.reshape(3,B//2,2).mean((0,2))
    lo,hi=np.quantile(means[ix].mean(1),[.025,.975])
    return dict(mean=float(means.mean()),lo=float(lo),hi=float(hi),seeds=cumulative.mean(1).tolist())
def verdict(stats,rates):
    g=stats['OOD']['FM-FMZSwap']
    if min(rates.values())<.8:return 'on hold because of insufficient public-reaction intervention'
    if g['hi']<4.5:return 'stop scaling up the large latent-path effect in this setting'
    if g['mean']>=4.5 and min(g['lo'],*g['seeds'],stats['ID']['FM-FMZSwap']['mean'],stats['OOD']['FM-FMSwap']['lo'])>0:
        return 'reaction use by the latent path: candidate'
    return 'reaction use by the latent path: on hold'
def publish():
    from shape_publish import package,report
    files=[dst(*args) for args in itertools.product(SS,ARMS,SPLITS)]
    assert set(files)==set((ROOT/'raw').glob('E294-*.npz'))
    ix=np.random.default_rng(BS).integers(128,size=(10000,128))
    stats={};rates={};data={}
    desc=PLAN.read_text().split('## Intervention and information')[1].split('## Verdict and service')[0]
    header='|Split|Method|Seed|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|'
    ep=['# E294 · All episodes',desc,header,'|---'*11+'|']
    gap=['# E294 · Pairwise cumulative differences',desc,'|Split|Contrast|Δ Return|95% interval|Per seed|Δ Cost|Δ violation rate|','|---'*7+'|']
    rows=['|Split|Method|Cumulative Return|Mean Cost|Episode violation rate|52·53·54|','|---'*6+'|']
    pairs=list(dict.fromkeys([('FM','FMZSwap'),('FM','FMReadSwap')]+[(m,m+'Swap') for m in BASE]+
                [(m,b) for m in ARMS for b in ('DPT','ASTEROID','Replay','FM') if m!=b]))
    for sp in SPLITS:
        stats[sp]={}
        w=bank(sp)
        z=probe(w)
        rates[sp]=float(np.any(z[::2]!=z[1::2],axis=(1,2)).mean())
        for m in ARMS:
            vals=[]
            for s in SS:
                with np.load(dst(s,m,sp)) as f:v=dict(f)
                replay(v,w,s,m,sp)
                vals.append(v['reward'])
            a=data[sp,m]=np.stack(vals)
            for s,y in zip((*SS,'mean'),[*a,a.mean(0)]):
                steps=y.mean(0)
                for t,r in enumerate(steps):
                    ep.append(f'|{sp}|{m}|{s}|{t+1}|{r:.5f}|—|—|{steps[:t+1].sum():.5f}|—|—|—|')
            v=stats[sp][m]=stats_for(a,ix)
            rows.append(f"|{sp}|{m} [mixed · includes heuristic]|{v['mean']:.5f}|—|—|"+' / '.join(f'{x:.4f}' for x in v['seeds'])+'|')
        for m,b in pairs:
            v=stats[sp][m+'-'+b]=stats_for(data[sp,m]-data[sp,b],ix)
            gap.append(f"|{sp}|{m}−{b}|{v['mean']:+.5f}|[{v['lo']:+.5f}, {v['hi']:+.5f}]|"+' / '.join(f'{x:+.4f}' for x in v['seeds'])+'|—|—|')
    dec=verdict(stats,rates)
    write(D/'statistics.json',verdict=dec,stats=stats,changed=rates)
    (D/'episodes.md').write_text('\n'.join(ep)+'\n')
    (D/'contrasts.md').write_text('\n'.join(gap)+'\n')
    g=stats['OOD']['FM-FMZSwap']
    lines=['# E294 · First reaction and two history paths on the same Alchemy inventory','',dec,'',
        f"Primary contrast OOD FM−FMZSwap {g['mean']:+.5f} [{g['lo']:+.5f}, {g['hi']:+.5f}], threshold +4.5. The two worlds and three fixed seeds were averaged first, then 128 pairs were resampled 10,000 times. Episode-1 reaction discrimination rate ID {rates['ID']:.2%}, OOD {rates['OOD']:.2%}.",
        desc,'Cost and violation rate undefined. [All episodes](E294/episodes.md) · [Paired differences](E294/contrasts.md) · [Verification](E294/check.json) · per-split episode and cumulative_return.','',*rows]
    jobs=[]
    for m in ARMS:
        for i,s in enumerate(SS):
            curve=[dict(episode=j+1) for j in range(10)]
            for sp in SPLITS:
                v=data[sp,m][i].mean(0)
                for t,row in enumerate(curve):
                    row[sp+'/episode']=t+1
                    row[sp+'/return']=float(v[t])
                    row[sp+'/cumulative_return']=float(v[:t+1].sum())
            md,rr=package('E294','Alchemy twins','FMZSwap',m,s,curve,eval_seed=[ES,ES+1],K=10,H=20,
                retained_history=True,trials_per_split=B,intervention=m,rules=desc)
            md['job_type']='eval'
            md['config'].update(comparison_suite='alchemy_twins',comparison_variable='first_trial_memory',training_budget='frozen E209')
            jobs.append((md,rr))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E294',lines,dec,files,lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    prepare()
    guard(True)
    if not (D/'check.json').exists():
        dispatch()
        guard(True)
        audit_banks()
        publish()
    else:
        for fn,h in read(D/'check.json')['sha256'].items():assert digest(ROOT/'raw'/fn)==h
    try:sub.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E294','E294')
    log('verified and published')
if __name__=='__main__':
    guard()
    arg=sys.argv[1]
    if arg=='register':
        assert not list((ROOT/'raw').glob('E294-*.npz'))
        m=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**m)
        guard(True)
    elif arg=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif arg=='sync':
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    elif arg.isdigit():worker(int(arg))
    else:raise ValueError(arg)
