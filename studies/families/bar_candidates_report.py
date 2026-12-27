from bar_candidates import *
from shape_publish import package,report

def rule(r,key,extra=False):
    x=r['OOD/'+key]
    if x['hi']<2:return 'rejected'
    if x['mean']>=2 and min(x['lo'],r['ID/'+key]['mean'],np.mean(x['seeds'][:4]),np.mean(x['seeds'][4:]))>0:
        if not extra or r['OOD/Full-Rank']['lo']>0:return 'supported'
    return 'on hold'

def decision(r):
    return rule(r,'Full-Fixed40',True)+' · additional 2%p OOD success gain from public-history correction'

def secondary(r):
    return rule(r,'Fixed40-CmdPair40_oracle2')

def combine(e,c,other,b):
    f=.6*e+.4*c
    out=dict(Fixed40=f,CmdPair40=.6*c+.4*other)
    a,d=np.argsort(-f,kind='stable')[:,:2].T
    i=np.arange(len(a))
    for m in METHODS[-4:]:
        gain=b[m+'_gain']
        assert np.isfinite(gain).all()
        z=np.full_like(f,-1e20)
        z[i,a]=np.where(gain>0,0,1)
        z[i,d]=1-z[i,a]
        out[m]=z
    return out

def pairing(trace):
    x=trace.reshape(-1,4,2)
    equal=(x[:,:,None,:]==x[:,None,:,:]).all(3)
    same_count=equal.sum(2)-1
    return np.bincount(same_count.ravel(),minlength=4).tolist()

def publish():
    verify()
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    rules='All policies [mixed · includes heuristic]. [ground-truth reference] Simulator geometry used. First contact is center 6 in both splits. Per-attempt values are relative to those attempting; cumulative values are relative to all worlds.'
    curves=['# E366 · All episodes',rules,desc,'','|Split|Method|Seed|k|Attempts|Success rate %|Return|Cumulative success rate %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E366 · Paired contrasts',rules,desc,'','|Split|Contrast|Mean|95% interval|90 / 91 / 92 / 93 / 94 / 95|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|']
    table=['|Split|Method|Success rate at attempt 1 %|Success rate within 2 attempts %|[ground-truth reference] Both candidates included %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|']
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
            with np.load(dst(s^1)) as partner:
                assert partner['seed']==(s^1) and partner['signature']==b['signature']
                logits={m:b[m+'_logits'].astype(float) for m in prev.METHODS}
                logits.update(combine(logits['DPTMask'],logits['DPTMaskCmd'],partner['DPTMaskCmd_logits'].astype(float),b))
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
                    top=np.argsort(-pred[pos*1024:(pos+1)*1024],kind='stable')[:,:2]
                    assert np.array_equal(a,top[:,0])
                    coverage=100.*(~active|bank['hit'][np.arange(1024)[:,None],top].any(1))
                    rows[1][t+'/oracle2']=float(coverage.mean())
                    arrays[f'{sp}_{s}_{m}']=np.c_[a,hit,ret,active,coverage,top[:,1]]
                    data[sp,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0],coverage],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                md,rec=package('E366','Push candidates','DPT',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                    trials_per_split=1024,rules=desc,gpu=str(b['name']),source='E363')
                md['job_type']='eval'
                if m.startswith('CmdPair'):md['config']['partner_seed']=s^1
                md['config'].update(comparison_suite='push_candidates',comparison_variable='candidate_coverage',training_budget='frozen E363, 0 updates')
                if m in METHODS[-4:]:
                    md['config']['training_budget']='frozen E363 + one ridge solve, E363/364 ID failures'
                    fit,trace=package('E366','Push candidates','DPT',m+'Fit',s,[dict(solve=1,mse=float(b[m+'_mse']),n=int(b[m+'_n']))],rules=desc,gpu=str(b['name']))
                    fit['job_type']='train'
                    fit['config'].update(comparison_suite='push_candidates',comparison_variable='candidate_coverage',training_budget='one ridge solve',source='E363+364 ID')
                    jobs.append((fit,trace))
                jobs.append((md,rec))
    write(D/'outcomes.npz',**arrays)
    diag=['|Split|Contrast (%p or cumulative Return difference)|Mean|95% interval|V100|A6000|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027810366+pos).integers(256,size=(10000,256))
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
            v[m]=np.stack([data[t,6,s,m] for s in SEEDS]).reshape(6,256,4,4).mean(2)
            ok,r,first,oracle=v[m].mean((0,1))
            table.append(f'|{t}|{m}|{first:.3f}|{ok:.3f}|{oracle:.3f}|{r:.4f}|—|—|')
        shown=[('Full',m) for m in ('Fixed40','Rank','Blind','End','DPT','ASTEROID','CmdPair40')]+[('Fixed40','CmdPair40')]
        for j,suffix in ((0,''),(1,'_return'),(3,'_oracle2')):
            for m,n in itertools.combinations(METHODS[::-1],2):
                if (n,m) in shown:m,n=n,m
                add(m+'-'+n+suffix,v[m][:,:,j]-v[n][:,:,j],w,(m,n) in shown)
    verdict=decision(stats)
    lines=['# E366 · Push Bar inclusion rate of two candidates and actual selection','',verdict,'',desc,'',rules,
           '[All episodes](E366/episodes.md) · [Paired contrasts](E366/contrasts.md)','',
           'Primary contrast Full−Fixed40. OOD success rate at least +2%p plus the pre-registered lower-bound and direction conditions. 6 fixed seeds, 10,000 resamples in units of 256 geometries.',
           '[ground-truth reference] Secondary Fixed40−CmdPair40 verdict on the 2%p two-candidate inclusion rate '+secondary(stats),
           '[ground-truth reference] _oracle2 is the candidate inclusion-rate difference, and actual contact happens once after the first failure. _return is the cumulative Return difference.',
           '',*diag,'',*table,'','W&B eval ID·OOD/episode, cumulative_success, cumulative_return, oracle2. W&B train uses the Fit suffix, solve, mse.']
    write(D/'counts.json',**counts)
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E366',lines,verdict,paths(),lambda:jobs)
    log(verdict)
