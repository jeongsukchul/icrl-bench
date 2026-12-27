from bar_new import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E303-*.npz'))==set(paths())
    description=PLAN.read_text().split('## Data and rules')[1].split('## Judgment')[0].strip()
    data={}
    jobs=[]
    fallback=[]
    curves=['# E303 · K2 all episodes · all methods [mixed · includes heuristic]',description,'',
        '|Split|Method|Seed|k|Attempts|Attempt success rate %|Attempt Return|Cumulative success rate %|Cumulative Return|Mean Cost|Violation rate|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for s,m in itertools.product(SEEDS,METHODS):
        rows=[{},{}]
        fam=m if m in METHODS[:4] else 'Joint'
        shift,outward=rules(s)
        for sp in SPLITS:
            with np.load(dst(s,m,sp)) as b,np.load(D/(sp+'.npz')) as bank:
                assert b['seed']==s and b['split']==sp and b['method']==m
                assert b['manifest']==digest(D/'manifest.json') and b['model']==digest(OLD/f'{fam}-{s}.pt')
                assert b['bank']==digest(D/(sp+'.npz')) and np.array_equal(bank['seed'],b['world'])
                a=b['choice']
                z=b['estimate']
                assert a.shape==(256,2) and np.isfinite(z).all() and np.isfinite(b['gradient']).all()
                assert (a[:,0]>=0).all() and (a<13).all() and (a>=-1).all()
                active=a>=0
                assert np.array_equal(active,b['active'])
                p=dist(a,m,shift,outward)
                np.testing.assert_array_equal(p,b['prob'])
                np.testing.assert_allclose(p.sum(2),active)
                hit=np.einsum('nka,na->nk',p,bank['hit'])
                ret=np.einsum('nka,na->nk',p,bank['ret'])
                np.testing.assert_allclose(hit,b['success'])
                np.testing.assert_allclose(ret,b['returns'],atol=1e-8)
                assert np.array_equal(a[:,1]<0,hit[:,0])
                succ=hit.cumsum(1)
                total=ret.cumsum(1)
                assert np.isfinite(total).all() and succ.max()<=1+1e-10
                if m not in METHODS[:2]:
                    idx=np.abs(z[:,:,None]-GRID/.162).argmin(-1)
                    assert np.array_equal(idx[active],a[active])
                if m in METHODS[4:]:
                    with np.load(dst(s,'Joint',sp)) as ref:
                        np.testing.assert_array_equal(ref['choice'][:,0],a[:,0])
                        np.testing.assert_array_equal(ref['estimate'][:,0],z[:,0])
                        mask=active[:,1]
                        np.testing.assert_allclose(np.clip(ref['estimate'][mask,1]-.1*b['gradient'][mask,1],-1,1),z[mask,1],atol=1e-6)
                        if m=='TrainShift':
                            with np.load(D/f'calibration-{s}.npz') as c:
                                bins=np.unique(c['actions'][:,:,1])
                                empty=np.setdiff1d(np.arange(13),bins)
                                fallback.append(f"- {sp} s{s} unobserved cells {empty.tolist()}, in-place substitution {np.isin(a[mask,1],empty).sum()}/{mask.sum()}")
                data[s,m,sp]=(100*succ,total)
                for k in range(2):
                    h=active[:,k]
                    assert h.any()
                    score,ok=ret[h,k].mean(),hit[h,k].mean()*100
                    r,sr=total[:,k].mean(),succ[:,k].mean()*100
                    rows[k].update({sp+'/'+key:float(value) for key,value in dict(episode=k+1,attempts=h.sum(),success=ok,
                        **{'return':score},cumulative_success=sr,cumulative_return=r).items()})
                    curves.append(f'|{sp}|{m}|{s}|{k+1}|{h.sum()}|{ok:.3f}|{score:.4f}|{sr:.3f}|{r:.4f}|—|—|')
        md,records=package('E303','Push transfer','TrainShift',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                       trials_per_split=256,rules=description)
        md['job_type']='eval'
        md['config'].update(comparison_suite='push_transfer',comparison_variable='guidance_assignment',training_budget='frozen E301 attempt 2, no updates')
        jobs.append((md,records))
    def arr(sp,m,i,k=1):return np.stack([data[s,m,sp][i][:,k] for s in SEEDS])
    entries={}
    table=['|Split|Method|Success rate at 1 episode %|Success rate within 2 episodes %|Cumulative Return|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|']
    pairs=['# E303 · Paired differences · all methods [mixed · includes heuristic]',description,'','|Split|Contrast|Metric|Mean|95% interval|52 / 53 / 54|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|---|']
    ix={t:np.random.default_rng(2026750303+j).integers(256,size=(10000,256)) for j,t in enumerate(SPLITS)}
    for sp in (*SPLITS,'Mix'):
        weights={'ID':.75,'OOD':.25} if sp=='Mix' else {sp:1.}
        for m in METHODS:
            first,r2,r=[sum(w*arr(t,m,i,k).mean() for t,w in weights.items()) for i,k in [(0,0),(0,1),(1,1)]]
            table.append(f'|{sp}|{m}|{first:.3f}|{r2:.3f}|{r:.4f}|—|—|')
        for a,b in itertools.combinations(METHODS[::-1],2):
            for i,metric in enumerate(('success_pp','return')):
                values={t:arr(t,a,i)-arr(t,b,i) for t in weights}
                seed=sum(w*values[t].mean(1) for t,w in weights.items())
                lo,hi=np.quantile(sum(w*values[t].mean(0)[ix[t]].mean(1) for t,w in weights.items()),[.025,.975])
                key=f'{sp}/{a}-{b}/{metric}'
                entries[key]=dict(mean=float(seed.mean()),lo=float(lo),hi=float(hi),seeds=seed.tolist())
                series=' / '.join(f'{u:+.4f}' for u in seed)
                pairs.append(f'|{sp}|{a}−{b}|{metric}|{seed.mean():+.4f}|[{lo:+.4f}, {hi:+.4f}]|{series}|—|—|')
    def gap(m,sp='Mix'):return entries[sp+'/Guided-'+m+'/success_pp']
    g=gap('TrainShift')
    ok=g['mean']>=5 and g['lo']>0 and min(g['seeds'])>0 and min(gap('TrainShift',t)['mean'] for t in SPLITS)>0 and min(gap(m)['lo'] for m in ('Joint','Outward'))>0
    verdict='added-value candidate · review independent task transfer' if ok else 'not met · below the 5%p practical size' if g['hi']<5 else 'on hold · added-value criterion for observation correction not met'
    lines=['# E303 · Push Bar observation correction versus fixed shift in independent worlds','',verdict,'',
        'The primary contrast is Guided−TrainShift on the mixed success rate within 2 episodes. Individual attempts are relative to attempters and cumulative values to all. [All episodes](E303/episodes.md) · [All paired differences](E303/contrasts.md)','',
        description,'','All methods [mixed · includes heuristic]','',*table,'','After averaging over fixed training seeds, 10,000 paired world resamples in each stratum. Difference in mixed success rate within 2 episodes and 95% interval.']
    for m in METHODS[:-1]:
        v=gap(m)
        lines.append(f"- Guided−{m} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    lines.extend(['','[heuristic] TrainShift substitutions for empty training cells',*fallback,'','ID·OOD/cumulative_success and cumulative_return of the local W&B eval.'])
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E303',lines,verdict,paths(),lambda:jobs)
    log(verdict)
