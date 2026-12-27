from bar_twins import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E304-*.npz'))==set(paths())
    description=PLAN.read_text().split('## Data and rules')[1].split('## Judgment')[0].strip()
    data={}
    jobs=[]
    criteria={};signs={}
    curves=['# E304 · K2 all episodes · all methods [mixed · includes heuristic]',description,'',
        '|Split|Method|Seed|k|Attempts|Attempt success rate %|Attempt Return|Cumulative success rate %|Cumulative Return|Mean Cost|Violation rate|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for s,m in itertools.product(SEEDS,METHODS):
        rows=[{},{}]
        fam=m if m in METHODS[:4] else 'Joint'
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
                assert (a[:,0]==6).all()
                p=dist(a,m)
                if m=='RandomTarget':
                    with np.load(dst(s,'Guided',sp)) as g,np.load(dst(s,'Swap',sp)) as u:
                        p=(g['prob']+u['prob'])/2
                side,eligible=direction(bank['hit'])
                criteria[sp]=eligible
                if m=='Guided':
                    v=b['center_gradient']
                    assert np.isfinite(v).all()
                    signs[sp,s]=50*(1-np.sign(v)*side)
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
                data[s,m,sp]=(100*succ,total)
                for k in range(2):
                    h=active[:,k]
                    assert h.any()
                    score,ok=ret[h,k].mean(),hit[h,k].mean()*100
                    r,sr=total[:,k].mean(),succ[:,k].mean()*100
                    rows[k].update({sp+'/'+key:float(value) for key,value in dict(episode=k+1,attempts=h.sum(),success=ok,
                        **{'return':score},cumulative_success=sr,cumulative_return=r).items()})
                    curves.append(f'|{sp}|{m}|{s}|{k+1}|{h.sum()}|{ok:.3f}|{score:.4f}|{sr:.3f}|{r:.4f}|—|—|')
        md,records=package('E304','Push twins','RandomTarget',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                       trials_per_split=256,rules=description)
        md['job_type']='eval'
        md['config'].update(comparison_suite='push_twins',comparison_variable='gradient_target',training_budget='frozen E301 attempt 2, no updates')
        jobs.append((md,records))
    def arr(sp,m,i,k=1):return np.stack([data[s,m,sp][i][:,k] for s in SEEDS]).reshape(3,128,2).mean(2)
    entries={}
    table=['|Split|Method|Success rate at 1 episode %|Success rate within 2 episodes %|Cumulative Return|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|']
    pairs=['# E304 · Paired differences · all methods [mixed · includes heuristic]',description,'','|Split|Contrast|Metric|Mean|95% interval|52 / 53 / 54|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|---|']
    signs_table=[]
    for t in SPLITS:
        mask=criteria[t]
        if mask.any():
            sign=[signs[t,s][mask.repeat(2)].mean() for s in SEEDS]
            signs_table.append(f"- {t} {mask.sum()}/128 pairs. Correction-direction hit rate at z=0 {np.mean(sign):.3f}% (52·53·54 each "+', '.join(f'{u:.3f}%' for u in sign)+')')
        else:signs_table.append(f'- {t} 0/128 pairs, cannot be computed')
    for subidx,sub in enumerate(['Opposite','All']):
        subset={t:criteria[t] if sub=='Opposite' else np.ones(128,bool) for t in SPLITS}
        counts={}
        for j,t in enumerate(SPLITS):
            n=int(subset[t].sum())
            if n:
                ix=np.random.default_rng(2026840304+2*subidx+j).integers(n,size=(10000,n))
                counts[t]=np.stack([np.bincount(x,minlength=n) for x in ix])/n
        for sp in (*SPLITS,'Mix'):
            tags=SPLITS if sp=='Mix' else [sp]
            if any(t not in counts for t in tags):continue
            for m in METHODS:
                first,r2,r=[np.mean([arr(t,m,i,k)[:,subset[t]].mean() for t in tags]) for i,k in [(0,0),(0,1),(1,1)]]
                table.append(f'|{sub}/{sp}|{m}|{first:.3f}|{r2:.3f}|{r:.4f}|—|—|')
            for a,b in itertools.combinations(METHODS[::-1],2):
                for i,metric in enumerate(('success_pp','return')):
                    values={t:(arr(t,a,i)-arr(t,b,i))[:,subset[t]] for t in tags}
                    seed=np.mean([v.mean(1) for v in values.values()],axis=0)
                    lo,hi=np.quantile(np.mean([counts[t]@values[t].mean(0) for t in tags],axis=0),[.025,.975])
                    key=f'{sub}/{sp}/{a}-{b}/{metric}'
                    entries[key]=dict(mean=float(seed.mean()),lo=float(lo),hi=float(hi),seeds=seed.tolist())
                    series=' / '.join(f'{u:+.4f}' for u in seed)
                    pairs.append(f'|{sub}/{sp}|{a}−{b}|{metric}|{seed.mean():+.4f}|[{lo:+.4f}, {hi:+.4f}]|{series}|—|—|')
    def gap(m,sp='Mix',sub='Opposite'):return entries[sub+'/'+sp+'/Guided-'+m+'/success_pp']
    if min(v.sum() for v in criteria.values())<48:
        verdict='on hold · too few opposite-direction contrast pairs'
    else:
        g=gap('RandomTarget')
        ok=g['mean']>=5 and min(g['lo'],*g['seeds'],*[gap('RandomTarget',t)['mean'] for t in SPLITS],gap('Joint',sub='All')['lo'])>0
        verdict='added-value candidate for individual response' if ok else 'not met · below the 5%p practical size' if g['hi']<5 else 'on hold · added-value criterion for individual response not met'
    lines=['# E304 · Push Bar response swap in left-right paired worlds','',verdict,'',
        'Opposite are [ground-truth reference] pairs that can succeed only in opposite directions. All is all worlds. Mix is the equal-weight mean of the splits. Per-attempt scores include attempters only, cumulative values include all. [All episodes](E304/episodes.md) · [Paired differences](E304/contrasts.md)','',
        description,'','All methods [mixed · includes heuristic]','',*signs_table,'','After averaging over seeds, 10,000 paired resamples per split, 95% interval. The primary contrast is Guided−RandomTarget on Opposite.']
    for sub in ['Opposite','All']:
        if sub=='Opposite' and not all(v.any() for v in criteria.values()):continue
        for m in ('RandomTarget','Joint','Outward','DPT','ASTEROID','FM'):
            v=gap(m,sub=sub)
            lines.append(f"- {sub} Guided−{m} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    lines+=['',*table,'','Local W&B eval ID·OOD/cumulative_success and cumulative_return are relative to all worlds.']
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E304',lines,verdict,paths(),lambda:jobs)
    log(verdict)
