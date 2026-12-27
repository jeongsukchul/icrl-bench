from bar_guided_385 import *
from shape_publish import package,report

def decision(r):
    x=r['OOD/Guided-Joint']
    base=r['ID/Guided-Joint']
    if x['hi']<3:return 'rejected · OOD observation-correction gain below 3%p'
    if x['mean']>=3 and min(x['lo'],r['OOD/Guided-Reverse']['lo'],r['OOD/Guided-Random']['lo'])>0 and base['mean']>=0 and base['lo']>=-2:
        controls=(*prev.METHODS,'Fixed40','Point','Gaussian','FM','Separate')
        win=all(r['OOD/Guided-'+m]['lo']>0 for m in controls)
        return 'supported · OOD observation-correction effect, advantage over all controls '+('supported' if win else 'undetermined')
    return 'on hold · OOD observation-correction gain undetermined'

def verify_samples(b):
    for name,src,direction in [('Guided','Joint',-1),('Reverse','Joint',1),('Separate','FM',-1),('Random','Joint',0)]:
        g=b[src+'_grad']
        assert np.isfinite(g).all() and g.shape==(2048,32)
        delta=direction*g if direction else b['signs']*np.abs(g)
        np.testing.assert_allclose(b[name+'_samples'],np.clip(b[src+'_samples']+.1*delta,-1,1),rtol=1e-5,atol=2e-6)
    assert np.isin(b['signs'],[-1,1]).all()

def pairing(trace):
    x=trace.reshape(-1,4,2)
    equal=(x[:,:,None,:]==x[:,None,:,:]).all(3)
    same_count=equal.sum(2)-1
    return np.bincount(same_count.ravel(),minlength=4).tolist()

def publish():
    verify()
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    rules='All policies [mixed · includes heuristic]. [ground-truth reference] Simulator geometry used. First contact at center 6 in both splits. Per-attempt values are relative to those who attempted, cumulative ones to all worlds.'
    curves=['# E385 · All episodes',rules,desc,'','|Split|Method|Seed|k|Attempts|Success rate %|Return|Cumulative success rate %|Cumulative Return|Mean Cost|Episode violation rate|Cumulative Cost|Cumulative episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E385 · Paired contrasts',rules,desc,'','|Split|Contrast|Mean|95% interval|90 / 91 / 92 / 93 / 94 / 95|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    table=['|Split|Method|Success rate at 1 %|Success rate within 2 %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    counts={};arrays={};banks={}
    with np.load(INPUT) as datafile:
        features=datafile['evaly']
    for j,t in enumerate(SPLITS):
        with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
        counts[t]=pairing(features[j*1024:(j+1)*1024,4:6])
    for s in SEEDS:
        with np.load(dst(s)) as b,np.load(prev.dst(s)) as old:
            assert b['seed']==s and b['signature']==digest(INPUT)
            assert ('V100' if s<94 else 'A6000') in str(b['name'])
            for m in prev.METHODS:
                ref=old[m+'_logits'][0]
                np.testing.assert_allclose(ref,b[m+'_ref'],atol=1e-4,rtol=1e-5)
                np.testing.assert_array_equal(ref.argmax(1),b[m+'_ref'].argmax(1))
            verify_samples(b)
            with np.load(trained(s)) as fit:
                assert fit['signature']==digest(FIT) and b['fit_sha']==digest(trained(s)) and fit['seed']==s
                assert fit['batches'].shape==fit['flags'].shape==(1200,128)
                for m in ('Point','Gaussian','FM','Joint','Forward'):
                    logs=fit[m+'_logs']
                    np.testing.assert_array_equal(logs[:,0],np.arange(50,1201,50))
                    assert np.isfinite(logs).all()
                    train=[dict(update=int(u),loss=float(l)) for u,l in logs]
                    md,rec=package('E385','Push guidance','DPT',m,s,train,rules=desc,gpu=str(fit['name']))
                    md['job_type']='train'
                    md['id']+='train'
                    md['config'].update(comparison_suite='push_guided',comparison_variable='gradient_direction',training_budget='384 worlds 1200x128',updates=1200)
                    jobs.append((md,rec))
            logits={m:b[m+'_logits'].astype(float) for m in prev.METHODS}
            logits['Fixed40']=.6*logits['DPTMask']+.4*logits['DPTMaskCmd']
            for m in METHODS[8:]:
                samples=b[m+'_samples']
                assert samples.shape==(2048,1 if m=='Point' else 32) and np.max(np.abs(samples))<=1
                choice=mode(samples)
                logits[m]=np.eye(13)[choice]
            assert tuple(logits)==METHODS
            for m,pred in logits.items():
                assert pred.shape==(2048,13) and np.isfinite(pred).all()
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                  for c in (6,):
                    bank=banks[sp]
                    t=sp if c==6 else sp+str(c)
                    a=pred[pos*1024:(pos+1)*1024].argmax(1)
                    active=~bank['hit'][:,c]
                    def score(k):return np.stack([bank[k][:,c],active*bank[k][np.arange(1024),a]],1)
                    hit=100.*score('hit');ret=score('ret')
                    arrays[f'{sp}_{s}_{m}']=np.c_[a,hit,ret,active]
                    data[sp,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|—|—|')
                md,rec=package('E385','Push guidance','DPT',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                    trials_per_split=1024,rules=desc,gpu=str(b['name']),source='E363' if m in METHODS[:8] else 'E385')
                md['job_type']='eval'
                md['config'].update(comparison_suite='push_guided',comparison_variable='gradient_direction',training_budget='frozen E363' if m in METHODS[:8] else '384 worlds 1200x128')
                jobs.append((md,rec))
    write(D/'outcomes.npz',**arrays)
    diag=['|Split|Contrast (%p or cumulative Return difference)|Mean|95% interval|V100|A6000|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2042120385+pos).integers(256,size=(10000,256))
        w=np.stack([np.bincount(v,minlength=256) for v in ix])/256
        def add(k,x,w,show=False):
            seeds=x.mean(1)
            avg=float(seeds.mean())
            lo,hi=np.percentile(w@x.mean(0),[2.5,97.5])
            stats[t+'/'+k]=dict(mean=avg,seeds=seeds.tolist(),lo=float(lo),hi=float(hi))
            series=' / '.join(f'{u:+.3f}' for u in seeds)
            pairs.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{series}|—|—|')
            if show:diag.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{seeds[:4].mean():+.3f}|{seeds[4:].mean():+.3f}|—|—|')
        v={}
        for m in METHODS:
            v[m]=np.stack([data[t,6,s,m] for s in SEEDS]).reshape(6,256,4,3).mean(2)
            ok,r,first=v[m].mean((0,1))
            table.append(f'|{t}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
        shown=[('Guided',m) for m in METHODS[:-1]]+[('Joint','FM'),('Separate','FM')]
        for j,suffix in enumerate(('','_return')):
            for m,n in itertools.combinations(METHODS[::-1],2):
                if (n,m) in shown:m,n=n,m
                add(m+'-'+n+suffix,v[m][:,:,j]-v[n][:,:,j],w,(m,n) in shown)
    verdict=decision(stats)
    assert len(jobs)==126
    lines=['# E385 · Push Bar command history and dynamics correction','',verdict,'',desc,'',rules,
           '[All episodes](E385/episodes.md) · [Paired contrasts](E385/contrasts.md)','',
           'Primary contrast Guided−Joint. 6 seeds fixed, 10,000 resamples over 256 geometry units. OOD is a geometry change. Cost, budget and violation rate undefined.',
           '',*diag,'',*table,'','W&B train update·loss, eval ID·OOD/episode, cumulative_success, cumulative_return.']
    write(D/'counts.json',**counts)
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    jobs.sort(key=lambda item:item[0]['job_type']!='eval')
    report('E385',lines,verdict,paths(),lambda:jobs)
    log(verdict)
