"""E307. Independent conditional path coverage, not a policy rollout."""
from pathlib import Path
import ctypes as ct
import fcntl,os,sys,itertools,json,traceback,time
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from fixed_trial import REPO,ROOT,P,out,raw,read,digest,write,paused
from shape_publish import report,package
D=out(307)
DEP=ROOT/'deps/dec20'
PLAN=REPO/'research/protocols/20261222_reach_geometry.md'
SS=(55,56,57)
SP=('ID','OOD')
ARMS=('Full','Prior','Normal','Bounded','Mean','Disk','Union')
N=4096
AMEND=REPO/'research/protocols/20261222_reach_geometry_amendment.md'
FILES=[Path(__file__),PLAN,AMEND,P/'shape_publish.py',P/'screen_world.py',P/'reach.c',DEP/'reach.so',DEP/'dmc_state.py']
def dst(s,sp):return raw(307,s,'Geometry',sp)
def meta():
    return dict(experiment_id='E307',comparison_suite='reach_geometry',comparison_variable='conditional_support',
        methods=['Geometry'],references=list(ARMS),seeds=list(SS),attempt=2,baseline='Bounded',training_budget='0 updates CPU',
        eval_seed=[2027070307+1000*s for s in SS],bootstrap_seed=[2027080307,2027080308],K=3,H=300,retained_history=True,
        trials_per_split=96,particles=N,expected=6,primary='OOD Full minus Bounded pp',threshold=5,
        evaluation_protocol='offline first-goal coverage after 300 misses, next 50 steps',tags=['E307','icrl-comparison','diagnostic'],
        trigger='6 archives and physical replay checks',template='ID OOD paired differences, conditional geometry per seed',
        protocol=digest(PLAN),files={str(f.relative_to(REPO)):digest(f) for f in FILES})
def guard():
    if paused(307):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and digest(D/'registered.md')==digest(PLAN)
    assert read(D/'manifest.json')==meta()
@lru_cache(None)
def arm():
    from screen_world import World
    return World(73,'ID')
def trace(start,command,goal=(2.,2.)):
    w=arm()
    t=np.empty((300,5))
    args=[np.array([goal,[2.,2.]],float),start,np.tile(command/.195,2),np.zeros(6),t]
    assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in args)
    w.run(ct.c_void_p(w.env.physics.model.ptr._address),1,2,*[ct.c_void_p(a.ctypes.data) for a in args])
    assert np.isfinite(t).all()
    return t
def points(r,n,lo=0.):
    angle=r.uniform(-np.pi,np.pi,n)
    rad=np.sqrt(r.uniform(lo**2,.195**2,n))
    return np.stack([rad*np.cos(angle),rad*np.sin(angle)],1)
def contact(path,x):
    return cKDTree(path).query(x,distance_upper_bound=.05)[0]<.05
def replay(start,cmd,t,goal):
    actual=trace(start,cmd,goal)
    steps=np.flatnonzero(np.linalg.norm(t[:,2:4]-goal,axis=1)<.05)
    k=steps[0] if len(steps) else len(t)
    np.testing.assert_allclose(actual[:k+1,:4][:len(t)],t[:k+1,:4],atol=1e-12,rtol=0)
    r=actual[:len(t),4]+.01*(actual[:len(t),:2]**2).sum(1)
    assert next(iter(np.flatnonzero(r>1e-10)),len(t))==k
    return k
def generate(seed):
    r=np.random.default_rng(seed)
    starts=r.uniform(-1,1,(2,2))*[np.pi,np.deg2rad(160)]
    cmd=points(r,17)
    first=trace(starts[0],cmd[0])
    paths=np.stack([trace(starts[1],a)[:50] for a in cmd[1:]])
    assert np.allclose(first[:,4],-.01*(first[:,:2]**2).sum(1))
    disk=None
    for sp,lo in zip(SP,(0.,.15)):
        train=points(r,N,lo)
        kept=~contact(first[:,2:4],train)
        assert kept.sum()>2
        mu=train[kept].mean(0)
        cov=np.cov(train[kept].T,bias=True)
        normal=r.multivariate_normal(mu,cov,N)
        weight=np.exp(-.5*(((train-mu)@np.linalg.inv(cov))*(train-mu)).sum(1))
        paths_xy=paths[:,:,2:4]
        a=np.stack([contact(z,train) for z in paths_xy])
        b=np.stack([contact(z,normal) for z in paths_xy])
        scores=np.stack([a[:,kept].mean(1),a.mean(1),b.mean(1),a@weight/weight.sum()])
        choice=scores.argmax(1)
        if disk is None:disk=int(choice[0])
        center=trace(starts[1],mu)[:50]
        # Independent integration points never enter a decision.
        test=points(r,N,lo)
        valid=~contact(first[:,2:4],test)
        assert valid.any() and not np.array_equal(test,train)
        cover=np.stack([contact(z,test) for z in paths_xy])
        mean=contact(center[:,2:4],test)
        freq=cover[:,valid].mean(1)
        union=cover[:,valid].any(0).mean()
        rate=100*np.r_[freq[choice],mean[valid].mean(),freq[disk],union]
        assert np.isfinite(rate).all()
        # Replay an actual missed world and its next path, preferring a hit for validation.
        ix=np.flatnonzero(valid & cover[choice[0]])
        j=(ix if len(ix) else np.flatnonzero(valid))[0]
        assert replay(starts[0],cmd[0],first,test[j])==300
        h=replay(starts[1],cmd[1+choice[0]],paths[choice[0]],test[j])
        assert (h<50)==cover[choice[0],j]
        # Second distance implementation on a systematic subset of the integration grid.
        np.testing.assert_array_equal(cdist(first[:,2:4],test[::64]).min(0)>=.05,valid[::64])
        for path,v in zip([*paths_xy,center[:,2:4]],[*cover,mean]):
            np.testing.assert_array_equal(cdist(path,test[::64]).min(0)<.05,v[::64])
        yield sp,dict(seed=seed,starts=starts,cmd=cmd,first=first,paths=paths,center=center,train=train,
            valid=valid,kept=kept,test=test,normal=normal,scores=scores,choice=choice,disk=disk,rate=rate,
            hit=cover,mean_hit=mean,mu=mu,cov=cov,hetero=union>freq.max(),replay=[j,h])
def eligible(s):
    p=ROOT/'raw'/f'E307-pilot-{s}.json'
    if p.exists():return read(p)['accepted']
    accepted=[]
    tested=[]
    for i in range(1000):
        if paused(307):raise SystemExit(8)
        seed=2027070307+1000*s+i
        r=np.random.default_rng(seed)
        starts=r.uniform(-1,1,(2,2))*[np.pi,np.deg2rad(160)]
        t=trace(starts[0],points(r,17)[0])[:,2:4]
        pilot=np.random.default_rng(2000*s+i)
        counts=[int((~contact(t,points(pilot,8192,lo))).sum()) for lo in (0.,.15)]
        tested.append([i,*counts])
        if min(counts)>=82:accepted.append(seed)
        if len(accepted)==32:break
    assert len(accepted)==32
    write(p,accepted=accepted,tested=tested)
    return accepted

def collect(s):
    missing=[sp for sp in SP if not dst(s,sp).exists()]
    if not missing:return
    rows={sp:[] for sp in missing}
    for i,seed in enumerate(eligible(s)):
        if paused(307):raise SystemExit(8)
        for sp,d in generate(seed):
            if sp in rows:rows[sp].append(d)
        if i%8==7:print('Geometry',s,i+1,flush=True)
    for sp,batch in rows.items():write(dst(s,sp),**{k:np.stack([r[k] for r in batch]) for k in batch[0]})
def analyze():
    stats={}
    values={s:{} for s in SS}
    table=['|Split|Data seed|'+ '|'.join(ARMS)+'|Conflicting bundles|','|---'*10+'|']
    for k,sp in enumerate(SP):
        chunks=[]
        count=0
        for s in SS:
            with np.load(dst(s,sp)) as d,np.load(dst(s,'ID')) as original:
                np.testing.assert_array_equal(d['seed'],eligible(s))
                np.testing.assert_array_equal(d['first'],original['first'])
                np.testing.assert_array_equal(d['paths'],original['paths'])
                np.testing.assert_array_equal(d['disk'],original['choice'][:,0])
                np.testing.assert_array_equal(d['choice'],d['scores'].argmax(2))
                runs=d['rate']
                assert runs.shape==(32,7) and np.isfinite(runs).all()
                v=d['valid'];h=d['hit']
                counts=(h&v[:,None]).sum(2)
                allhit=(h.any(1)&v).sum(1)
                np.testing.assert_array_equal(d['hetero'],allhit>counts.max(1))
                n=int(d['hetero'].sum())
                actual=np.c_[np.take_along_axis(counts,d['choice'],axis=1),(d['mean_hit']&v).sum(1),
                             counts[np.arange(32),d['disk']],allhit]/v.sum(1)[:,None]
                np.testing.assert_allclose(actual*100,runs)
            count+=n
            chunks.append(runs)
            table.append(f'|{sp}|{s}|'+''.join(f'{x:.4f}|' for x in runs.mean(0))+str(n)+'|')
            row=values[s]
            row[sp+'/heterogeneous_n']=n
            for j,key in enumerate(ARMS):
                row[sp+'/'+key.lower()+'_pct']=float(runs[:,j].mean())
                if j:row[sp+'/full_minus_'+key.lower()+'_pp']=float((runs[:,0]-runs[:,j]).mean())
        r=np.vstack(chunks)
        diff=r[:,:1]-r[:,1:]
        ix=np.random.default_rng(2027080307+k).integers(96,size=(10000,96))
        ci=np.percentile(diff[ix].mean(1),[2.5,97.5],axis=0)
        stats[sp]=dict(mean=r.mean(0).tolist(),delta=diff.mean(0).tolist(),ci=ci.tolist(),heterogeneous=count)
    o=stats['OOD']
    ok=(o['delta'][2]>=5 and min(o['ci'][0][:4])>0 and stats['ID']['delta'][2]>=0
        and all(row['OOD/full_minus_bounded_pp']>0 for row in values.values()) and o['heterogeneous']>=48)
    verdict='residual-region value candidate' if ok else 'below threshold · below practical size versus the support-restricted normal' if o['ci'][1][2]<5 else 'on hold · residual-region value criterion not met'
    return stats,verdict,table,values
def run():
    guard()
    for s in SS:
        collect(s)
    stats,verdict,table,values=analyze()
    rules=AMEND.read_text()+'\n[Initial registration and error record](E307/attempt1/registered.md)\n\n'+PLAN.read_text().split('## Method')[1].split('## Criteria')[0].strip()
    lines=['# E307 · Reacher2 first-goal area diagnostic','',verdict,'',rules,'',
           '10,000 paired resamples of the 96 path bundles. Means are in %, and differences versus Full are Full minus each reference in %p with 95% intervals. [Per-seed diagnostic](E307/cells.md).',
           '|Split|Full|Full−Prior|Full−Normal|Full−Bounded|Full−Mean|Full−Disk|Full−Union|Conflicting bundles|','|---'*9+'|']
    for sp,d in stats.items():
        lines.append(f"|{sp}|{d['mean'][0]:.3f}|"+''.join(f"{a:+.3f} [{b:+.3f}, {c:+.3f}]|" for a,b,c in zip(d['delta'],*d['ci']))+str(d['heterogeneous'])+'/96|')
    jobs=[]
    for s,row in values.items():
        md,records=package('E307','Reacher2 geometry','Bounded','Geometry',s,[row],K=3,H=300,history='first miss retained',rules=rules)
        md['config'].update(attempt=2,world_seeds=eligible(s),comparison_suite='reach_geometry',comparison_variable='conditional_support',eval_seed=2027070307+1000*s)
        jobs.append((md,records))
    files=[dst(s,sp) for s,sp in itertools.product(SS,SP)]
    files.extend(ROOT/'raw'/f'E307-pilot-{s}.json' for s in SS)
    guard()
    if not (D/'check.json').exists():
        (D/'cells.md').write_text('\n'.join(['# E307 · conditional reach rate (%)',rules,*table])+'\n')
        write(D/'statistics.json',**stats)
        (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
        report('E307',lines,verdict,files,lambda:jobs)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in files}
    assert read(D/'statistics.json')==stats and read(D/'check.json')['verdict']==verdict
    try:
        from length_finish import publish,pending
        publish([j for j in jobs if pending(j)])
    except Exception:traceback.print_exc()
    from finalize import finalize
    guard()
    finalize('E307','E307')
if __name__=='__main__':
    if sys.argv[1]=='register':
        D.mkdir(exist_ok=True)
        assert not paused(307) and not any(D.iterdir()) and not any(dst(s,sp).exists() for s,sp in itertools.product(SS,SP))
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
        guard()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
