from bar_profile_388 import *
from shape_publish import package,report

PROFILES=('GlobalProfile','FailureProfile','VisibilityProfile')
def decision(r):
    ni=[r[sp+'/VisibilityProfile-GaussianMean'] for sp in SPLITS]
    gain=r['OOD/VisibilityProfile-GlobalProfile']
    if all(x['lo']>-2 for x in ni) and gain['mean']>=3 and gain['lo']>0:
        result='supported'
    elif any(x['hi']< -2 for x in ni) or gain['hi']<3:
        result='rejected'
    else:
        result='on hold'
    return 'non-inferiority to the with/without-history variance and gain over the batch-common variance both met: '+result

def verify_profiles(f,failed):
    fail=failed[f['batches']]
    seen=fail & f['flags']
    info={}
    for m,groups in zip(PROFILES,[(np.ones_like(seen),),(~fail,fail&~seen,seen),(~seen,seen)]):
        sq=f[m+'_squared'].astype(float)
        var=f[m+'_variances'].astype(float)
        assert sq.shape==(1200,128) and np.isfinite(sq).all() and sq.min()>=0
        assert var.shape==(1200,3)
        assigned=np.zeros_like(sq)
        checks=[]
        for i,mask in enumerate(groups):
            n=mask.sum(1)
            raw=np.sum(np.where(mask,sq,0),axis=1)/n.clip(1)
            v=raw.clip(np.exp(-8),np.exp(2))
            np.testing.assert_allclose(v,var[:,i],rtol=2e-5,atol=1e-9)
            assigned+=mask*v[:,None]
            checks.append(dict(min_size=int(n.min()),empty=int(sum(n==0)),low=int(sum((n>0)&(raw<np.exp(-8)))),high=int(sum(raw>np.exp(2))),median=float(np.median(v[n>0]))))
        losses=.5*np.mean(np.log(assigned)+sq/assigned,axis=1)
        np.testing.assert_allclose(losses[49::50],f[m+'_logs'][:,1],atol=3e-6,rtol=1e-5)
        info[m]=checks
    return info

def exact(mu,sd):
    from math import erf
    edges=(GRID[1:]+GRID[:-1])/(2*.162)
    cdf=.5+.5*np.vectorize(erf)((edges-mu)/sd/np.sqrt(2))
    masses=np.diff(cdf,axis=1,prepend=0.,append=1.)
    assert masses.min()>=0
    np.testing.assert_allclose(masses.sum(1),1)
    return masses

from guided_report_385 import verify_samples
def pairing(trace):
    x=trace.reshape(-1,4,2)
    equal=(x[:,:,None,:]==x[:,None,:,:]).all(3)
    same_count=equal.sum(2)-1
    return np.bincount(same_count.ravel(),minlength=4).tolist()

def publish():
    verify()
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    rules='All policies [mixed · includes heuristic]. [ground-truth reference] simulator geometry used. First-contact center 6 on both splits. Per-attempt values are relative to those who attempted; cumulative values are relative to all worlds.'
    curves=['# E388 · all episodes',rules,desc,'','|Split|Method|Seed|k|Attempts|Success rate %|Return|Cumulative success rate %|Cumulative Return|Mean Cost|Episode violation rate|Cumulative Cost|Cumulative episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E388 · paired contrasts',rules,desc,'','|Split|Contrast|Mean|95% interval|90 / 91 / 92 / 93 / 94 / 95|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    table=['|Split|Method|Success rate at episode 1 %|Success rate within 2 episodes %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    counts={};arrays={};banks={};profile_info={};sensitivity={}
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
                with np.load(FIT) as train_input: profile_info[str(s)]=verify_profiles(fit,train_input['failed'])
                with np.load(parent.trained(s)) as oldfit:
                    for k in oldfit.files:
                        if k in ('flags','batches','torch_version') or k.startswith(('RandomKeep_','SeenOnly_','FixedUnit_','FixedMedian_','Point_','Gaussian_','FM_','Joint_','Forward_')):
                            np.testing.assert_array_equal(fit[k],oldfit[k])
                    assert fit['median_sd']==b['median_sd'] and 0<float(fit['median_sd'])<=np.e
                for m in PROFILES:
                    logs=fit[m+'_logs']
                    np.testing.assert_array_equal(logs[:,0],np.arange(50,1201,50))
                    assert np.isfinite(logs).all()
                    train=[dict(update=int(u),loss=float(l)) for u,l in logs]
                    md,rec=package('E388','Push profile','DPT',m,s,train,rules=desc,gpu=str(fit['name']))
                    md['job_type']='train'
                    md['id']+='train'
                    md['config'].update(comparison_suite='push_profile',comparison_variable='loss_profile',training_budget='384 worlds 1200x128',updates=1200)
                    jobs.append((md,rec))
            logits={m:b[m+'_logits'].astype(float) for m in prev.METHODS}
            logits['Fixed40']=.6*logits['DPTMask']+.4*logits['DPTMaskCmd']
            for m in METHODS[8:13]:
                samples=b[m+'_samples']
                assert samples.shape==(2048,1 if m in ('Point','FixedUnit','FixedMedian') else 32) and np.max(np.abs(samples))<=1
                choice=mode(samples)
                logits[m]=np.eye(13)[choice]
            mu,sd=b['mu'],b['sd']
            assert mu.shape==sd.shape==(2048,1) and np.isfinite(mu).all() and (sd>0).all()
            np.testing.assert_allclose(np.clip(mu+b['noise']*sd,-1,1),b['Gaussian_samples'],atol=2e-6)
            logits['GaussianVote']=np.eye(13)[mode(b['Gaussian_samples'])]
            logits['ConstantVote']=np.eye(13)[mode(np.clip(mu+b['noise']*b['median_sd'],-1,1))]
            logits['Exact']=exact(mu,sd)
            logits['GaussianMean']=np.eye(13)[label(mu[:,0])]
            for m in ('RandomKeep','SeenOnly',*PROFILES):
                z=b[m+'_samples']
                assert z.shape==(2048,1) and np.isfinite(z).all() and np.max(np.abs(z))<=1
                logits[m]=np.eye(13)[label(z[:,0])]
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
                md,rec=package('E388','Push profile','DPT',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                    trials_per_split=1024,rules=desc,gpu=str(b['name']),source='E363' if m in METHODS[:8] else 'E388' if m in PROFILES else 'E387' if m in ('RandomKeep','SeenOnly') else 'E386' if m in METHODS[11:13] else 'E385')
                md['job_type']='eval'
                md['config'].update(comparison_suite='push_profile',comparison_variable='loss_profile',training_budget='frozen E363' if m in METHODS[:8] else '384 worlds 1200x128')
                jobs.append((md,rec))
    write(D/'outcomes.npz',**arrays)
    diag=['|Split|Contrast (%p or cumulative Return difference)|Mean|95% interval|V100|A6000|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2042420388+pos).integers(256,size=(10000,256))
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
        shown=[('VisibilityProfile',m) for m in METHODS[:-1]]+[('GaussianMean','FixedUnit')]
        sample=np.random.default_rng(2042430388+pos).integers(6,size=(10000,6))
        for m in ('GaussianMean','GlobalProfile','FailureProfile','SeenOnly'):
            diff=(v['VisibilityProfile']-v[m])[:,:,0].mean(1)
            sensitivity[t+'/'+m]=np.percentile(diff[sample].mean(1),[2.5,97.5]).tolist()
        for j,suffix in enumerate(('','_return')):
            for m,n in itertools.combinations(METHODS[::-1],2):
                if (n,m) in shown:m,n=n,m
                add(m+'-'+n+suffix,v[m][:,:,j]-v[n][:,:,j],w,(m,n) in shown)
    marginal=[]
    for sp in SPLITS:
        hits=banks[sp]['hit']
        for m in ('VisibilityProfile','GlobalProfile','GaussianMean','FailureProfile'):
            acc=[]
            for seed in SEEDS:
                acts=arrays[f'{sp}_{seed}_{m}'][:,0].astype(int)
                freq=np.eye(13)[acts].reshape(256,4,13).sum(1)
                others=(freq.sum(0)-freq)/(1024-4)
                acc.append(100*(hits*others.repeat(4,0)).sum(1).mean())
            marginal.append(f'{sp} {m} {np.mean(acc):.3f}%')
    verdict=decision(stats)
    assert len(jobs)==150 and len(stats)==924
    lines=['# E388 · Push Bar error weighting by presence of history','',verdict,'',desc,'',rules,
           '[All episodes](E388/episodes.md) · [paired contrasts](E388/contrasts.md)','',
           'Primary contrasts: non-inferiority of VisibilityProfile−GaussianMean and superiority of VisibilityProfile−GlobalProfile. 6 seeds fixed, 10,000 resamples in units of 256 geometries. OOD is a geometry change. Cost·budget·violation rate undefined.',
           '[ground-truth reference] [heuristic] Expected second-attempt success rate when actions of other geometries are assigned uniformly (descriptive statistic) '+', '.join(marginal),'',*diag,'',*table,'','W&B train update·loss, eval ID·OOD/episode, cumulative_success, cumulative_return.']
    write(D/'profiles.json',**profile_info)
    write(D/'seed_sensitivity.json',**sensitivity)
    lines.extend(['','[Variance and boundary reach per training group](E388/profiles.json) · [seed-resampling sensitivity](E388/seed_sensitivity.json)'])
    write(D/'counts.json',**counts)
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    jobs.sort(key=lambda item:item[0]['job_type']!='eval')
    report('E388',lines,verdict,paths(),lambda:jobs)
    log(verdict)
