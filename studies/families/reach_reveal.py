"""E308. Offline matched information intervention on independent first misses."""
from pathlib import Path
import fcntl,os,sys,itertools,json,traceback
import numpy as np
from scipy.spatial.distance import cdist
from fixed_trial import REPO,ROOT,P,out,raw,read,digest,write,paused
from shape_publish import report,package
import reach_geometry as geo
D=out(308)
PLAN=REPO/'research/protocols/20261222_reach_reveal.md'
SS=(58,59,60)
SP=('ID','OOD')
N=8192
BOOT=2027100308
ARMS=['Full50','Bounded50','Full300','Bounded300','Known']
KEYS=['interaction','full300_minus_bounded300','full50_minus_bounded50','full_reveal','bounded_reveal','known_minus_full300','signal_contrast']
def dst(s,sp):return raw(308,s,'Reveal',sp)
def meta():
    files=[Path(__file__),PLAN,P/'reach_geometry.py',*geo.FILES[3:]]
    return dict(experiment_id='E308',comparison_suite='reach_reveal',comparison_variable='history_by_representation',
        methods=['Reveal'],references=ARMS,seeds=list(SS),attempt=1,baseline='Bounded',training_budget='0 updates CPU',
        eval_seed=[2027090308+1000*s for s in SS],bootstrap_seed=BOOT,K=3,H=300,retained_history=True,
        trials_per_split=96,particles=N,expected=6,primary='OOD interaction pp',threshold=5,
        evaluation_protocol='offline opportunity at 50 after identical 300-step misses, reveal 50/300, blind to split',
        tags=['E308','icrl-comparison','diagnostic'],trigger='6 archives, common choices, physical replay, distance checks',
        template='ID OOD paired differences, by seed',protocol=digest(PLAN),
        files={str(f.relative_to(REPO)):digest(f) for f in files})
def guard():
    if paused(308):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and digest(D/'registered.md')==digest(PLAN)
    assert read(D/'manifest.json')==meta()
def score(x,eligible,miss,hit):
    keep=eligible&miss
    fallback=keep.sum()<3
    if fallback:keep=eligible.copy()
    mu=x[keep].mean(0)
    cov=np.cov(x[keep].T,bias=True)
    weight=eligible*np.exp(-.5*(((x-mu)@np.linalg.inv(cov))*(x-mu)).sum(1))
    weight/=weight.sum()
    return np.stack([hit[:,keep].mean(1),hit@weight]),weight[~miss].sum(),fallback
def calculate(seed):
    r=np.random.default_rng(seed)
    starts=r.uniform(-1,1,(2,2))*[np.pi,np.deg2rad(160)]
    commands=geo.points(r,17)
    first=geo.trace(starts[0],commands[0])
    paths=np.stack([geo.trace(starts[1],a)[:50] for a in commands[1:]])
    x=geo.points(r,N)
    allpts=np.ones(N,bool)
    h=np.stack([geo.contact(p[:,2:4],x) for p in paths])
    properties=[]
    for t in (50,300):
        miss=~geo.contact(first[:t,2:4],x)
        properties.append(score(x,allpts,miss,h))
    scores=np.concatenate([a[0] for a in properties])
    actions=scores.argmax(1)
    mass=np.array([a[1] for a in properties])
    for sp in SP:
        scope=allpts if sp=='ID' else np.linalg.norm(x,axis=1)>=.15
        known,_,fb=score(x,scope,miss,h)
        idx=np.r_[actions,known[0].argmax()]
        test=geo.points(r,N,0 if sp=='ID' else .15)
        valid=~geo.contact(first[:,2:4],test)
        covered=np.stack([geo.contact(p[:,2:4],test) for p in paths])
        counts=(covered&valid).sum(1)
        np.testing.assert_array_equal(valid[::32],cdist(test[::32],first[:,2:4]).min(1)>=.05)
        for path,row in zip(paths,covered):
            np.testing.assert_array_equal(row[::32],cdist(test[::32],path[:,2:4]).min(1)<.05)
        good=np.flatnonzero(valid&covered[idx[2]])
        possible=np.flatnonzero(valid)
        j=int(good[0] if good.size else possible[0] if possible.size else 0)
        k=geo.replay(starts[0],commands[0],first,test[j])
        assert (k==300)==valid[j]
        k2=geo.replay(starts[1],commands[idx[2]+1],paths[idx[2]],test[j])
        assert (k2<50)==covered[idx[2],j]
        yield sp,dict(seed=seed,starts=starts,cmd=commands,first=first,paths=paths,train=x,test=test,
            valid=valid,hit=covered,weights=mass,choice=idx,scores=np.vstack([scores,known[0]]),
            meas=np.r_[counts[idx],valid.sum()],fallback=[a[2] for a in properties]+[fb],replay=[j,k,k2])
def collect(s):
    rows={sp:[] for sp in SP if not dst(s,sp).exists()}
    if not rows:return
    for i in range(32):
        if paused(308):raise SystemExit(8)
        for sp,row in calculate(2027090308+s*1000+i):
            if sp in rows:rows[sp].append(row)
        if i%8==7:print('E308',s,i+1,flush=True)
    for sp,batch in rows.items():
        write(dst(s,sp),**{k:np.stack([row[k] for row in batch]) for k in batch[0]})
def load():
    prior=set()
    for s in geo.SS:
        with np.load(geo.dst(s,'ID')) as data:prior.update(map(bytes,data['starts']))
    mats={sp:[] for sp in SP}
    for s in SS:
        with np.load(dst(s,'ID')) as left,np.load(dst(s,'OOD')) as right:
            for name in ('starts','cmd','first','paths','weights','train','seed'):np.testing.assert_array_equal(left[name],right[name])
            np.testing.assert_array_equal(left['choice'][:,:4],right['choice'][:,:4])
            assert not prior.intersection(map(bytes,left['starts']))
            prior.update(map(bytes,left['starts']))
            assert len(set(map(bytes,left['starts'])))==32
            signal=np.diff(left['weights'],axis=1).ravel()
            high=np.zeros(32,bool)
            high[np.argsort(-signal,kind='stable')[:16]]=True
            for sp,d in zip(SP,[left,right]):
                np.testing.assert_array_equal(d['seed'],2027090308+s*1000+np.arange(32))
                np.testing.assert_array_equal(d['scores'].argmax(2),d['choice'])
                v=d['valid']
                num=(d['hit']&v[:,None]).sum(2)
                np.testing.assert_array_equal(d['meas'],np.c_[np.take_along_axis(num,d['choice'],1),v.sum(1)])
                m=d['meas'].astype(float)
                mats[sp].append(np.c_[m,m*high[:,None],m*(~high)[:,None]])
    return {sp:np.stack(v) for sp,v in mats.items()}
def metrics(total):
    t=total.reshape(*total.shape[:-1],3,6)
    den=t[...,5]
    rates=t[...,:5]*100/np.maximum(den[...,None],1)
    f,b,g,c,k=np.moveaxis(rates,-1,0)
    interaction=(g-c)-(f-b)
    vals=np.stack([interaction[...,0],(g-c)[...,0],(f-b)[...,0],(g-f)[...,0],(c-b)[...,0],(k-g)[...,0],
        interaction[...,1]-interaction[...,2]],axis=-1)
    return vals,rates[...,0,:],bool(np.all(den>0))
def analyze(mats):
    stats={};rows={s:{} for s in SS}
    ix=np.random.default_rng(BOOT).integers(32,size=(10000,3,32))
    cells=['|Split|Seed|Failure point|'+ '|'.join(ARMS+KEYS)+'|','|---'*15+'|']
    for sp,a in mats.items():
        est,rates,ok=metrics(a.sum((0,1)))
        by,rt,v=metrics(a.sum(1))
        boot,_,w=metrics(a[np.arange(3)[None,:,None],ix].sum((1,2)))
        ci=np.percentile(boot,[2.5,97.5],axis=0)
        stats[sp]=dict(mean=est.tolist(),ci=ci.tolist(),rates=rates.tolist(),by=by.tolist(),valid=ok and v and w)
        for i,s in enumerate(SS):
            count=int(a[i,:,5].sum())
            vals=np.r_[rt[i],by[i]]
            names=[k+'_pct' for k in ARMS]+[k+'_pp' for k in KEYS]
            rows[s].update({sp+'/'+key:float(val) for key,val in zip(names,vals)})
            rows[s][sp+'/miss_count']=count
            cells.append(f'|{sp}|{s}|{count}|'+''.join(f'{x:.4f}|' for x in vals))
    o=stats['OOD']
    lo,hi=o['ci']
    win=min(o['mean'][:2])>=5 and min(lo[0],lo[1],lo[3])>0 and min(v[0] for v in o['by'])>0 and stats['ID']['mean'][0]>=0
    verdict=('on hold · failure denominator not secured' if not all(x['valid'] for x in stats.values()) else
             'candidate for a history-representation interaction' if win else 'below threshold · distribution value of additional history below the practical criterion' if min(hi[:2])<5 else 'on hold · distribution-value criterion of additional history not met')
    return stats,rows,cells,verdict
def run():
    guard()
    for s in SS:collect(s)
    stats,rows,cells,verdict=analyze(load())
    assert all(row['valid'] for row in stats.values()),'zero denominator, hold for review'
    rules=PLAN.read_text().split('## Method')[1].split('## Verdict')[0].strip()
    lines=['# E308 · Reacher2 amount of revealed failure history and distribution representation','',verdict,'',rules,'',
           'The primary contrast interaction is (Full300−Bounded300)−(Full50−Bounded50). signal_contrast is the primary-contrast difference between the top and bottom public signal. 10,000 paired path resamples within seed. [Per-seed diagnostic](E308/cells.md).',
           '|Split|'+ '|'.join(ARMS)+'|','|---'*6+'|']
    for sp,d in stats.items():lines.append('|'+sp+'|'+''.join(f'{x:.3f}%|' for x in d['rates']))
    lines+=['','|Split|Contrast|Difference %p|95% interval|58 / 59 / 60|','|---'*5+'|']
    for sp,d in stats.items():
        for name,a,b,c,v in zip(KEYS,d['mean'],*d['ci'],np.array(d['by']).T):
            lines.append(f'|{sp}|{name}|{a:+.3f}|[{b:+.3f}, {c:+.3f}]|'+' / '.join(f'{x:+.3f}' for x in v)+'|')
        fb=np.zeros(3,int)
        for s in SS:
            with np.load(dst(s,sp)) as z:fb+=z['fallback'].sum(0)
        lines.append(f'|{sp}|[heuristic] Number of pre-exclusion distribution fallbacks|50 / 300 / Known|—|'+ ' / '.join(map(str,fb))+'|')
    jobs=[]
    for s,row in rows.items():
        md,records=package('E308','Reacher2 reveal','Bounded','Reveal',s,[row],K=3,H=300,history='50 vs 300 positions of same miss',rules=rules)
        md['config'].update(comparison_suite='reach_reveal',comparison_variable='history_by_representation',eval_seed=2027090308+1000*s)
        jobs.append((md,records))
    files=[dst(s,sp) for s,sp in itertools.product(SS,SP)]
    guard()
    if not (D/'check.json').exists():
        (D/'cells.md').write_text('\n'.join(['# E308 · conditional reach rate (%) and difference (%p)',rules,*cells])+'\n')
        write(D/'statistics.json',**stats)
        (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
        report('E308',lines,verdict,files,lambda:jobs)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in files}
    assert read(D/'statistics.json')==stats and read(D/'check.json')['verdict']==verdict
    try:
        from length_finish import publish,pending
        publish([j for j in jobs if pending(j)])
    except Exception:traceback.print_exc()
    from finalize import finalize
    guard()
    finalize('E308','E308')
if __name__=='__main__':
    if sys.argv[1]=='register':
        D.mkdir(exist_ok=True)
        assert not paused(308) and not any(D.iterdir()) and not any(dst(s,sp).exists() for s,sp in itertools.product(SS,SP))
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
        guard()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
