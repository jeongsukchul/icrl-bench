from bar_range import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E305-*.npz'))==set(paths())
    description=PLAN.read_text().split('## Data and rules')[1].split('## Judgment')[0].strip()
    data={}
    jobs=[]
    aux={}
    curves=['# E305 · K2 all episodes · all methods [mixed · includes heuristic]',description,'',
        '|Split|Method|Seed|k|Attempts|Attempt success rate %|Attempt Return|Cumulative success rate %|Cumulative Return|Mean Cost|Violation rate|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for s,m in itertools.product(SEEDS,METHODS):
        rows=[{},{}]
        fam=m if m in METHODS[:4] else 'Joint'
        for sp in SPLITS:
            with np.load(dst(s,m,sp)) as b,np.load(D/(sp+'.npz')) as bank:
                assert b['seed']==s and b['split']==sp and b['method']==m
                src=OLD/f'{fam}-{s}.pt' if m in METHODS[:5] else D/(sp+'.npz') if m.startswith('Truth') else D/f'C{s}.npz'
                assert b['manifest']==digest(D/'manifest.json') and b['model']==digest(src)
                assert b['bank']==digest(D/(sp+'.npz')) and np.array_equal(bank['seed'],b['world'])
                a=b['choice']
                z=b['estimate']
                assert a.shape==(256,2) and np.isfinite(z).all() and np.isfinite(b['gradient']).all()
                assert (a[:,0]>=0).all() and (a<13).all() and (a>=-1).all()
                active=a>=0
                assert np.array_equal(active,b['active'])
                assert (a[:,0]==6).all()
                p=dist(a)
                if m.endswith('Rand'):
                    p=randomize(p)
                    with np.load(dst(s,m[:-4],sp)) as other:
                        np.testing.assert_array_equal(other['choice'],a)
                if m in METHODS[5:]:
                    with np.load(D/f'C{s}.npz') as ref:
                        expected=bank['z'] if m.startswith('Truth') else lookup(bank['y'][:,6],ref,m.startswith('Wide'))
                    np.testing.assert_allclose(z[active[:,1],1],expected[active[:,1]],atol=1e-7)
                if not m.endswith('Rand'):
                    both=active[:,1].reshape(-1,2).all(1)
                    choices=a[:,1].reshape(-1,2)[both]
                    row=[len(choices),100*np.mean(choices[:,0]!=choices[:,1])]
                    if m not in METHODS[:2]:
                        vals=z[:,1].reshape(-1,2)[both]
                        rank=np.sign(abs(vals[:,1])-abs(vals[:,0]))
                        row.extend([50*(1+rank.mean()),np.abs(vals-bank['z'].reshape(-1,2)[both]).mean()])
                    aux[sp,s,m]=row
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
                if m=='Guided':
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
        md,records=package('E305','Push range','WideRand',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                       trials_per_split=256,rules=description)
        md['job_type']='eval'
        md['config'].update(comparison_suite='push_range',comparison_variable='response_assignment',training_budget='frozen E301 attempt 2, no updates')
        jobs.append((md,records))
    def arr(sp,m,i,k=1):return np.stack([data[s,m,sp][i][:,k] for s in SEEDS]).reshape(3,128,2).mean(2)
    entries={}
    table=['|Split|Method|Success rate at attempt 1 %|Success rate within 2 attempts %|Cumulative Return|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|']
    pairs=['# E305 · Paired differences · all methods [mixed · includes heuristic]',description,'','|Split|Contrast|Metric|Mean|95% interval|52 / 53 / 54|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|---|']
    diagnostics=['|Split|Method|Pairs with first failure on both sides|Different cells %|Distance-rank hit %|z absolute error|','|---|---|---|---|---|---|']
    for j,t in enumerate(SPLITS):
        ix=np.random.default_rng(2026950305+j).integers(128,size=(10000,128))
        counts=np.stack([np.bincount(v,minlength=128) for v in ix])/128
        for m in METHODS:
            first,sr,r=[arr(t,m,i,k).mean() for i,k in [(0,0),(0,1),(1,1)]]
            table.append(f'|{t}|{m}|{first:.3f}|{sr:.3f}|{r:.4f}|—|—|')
            if not m.endswith('Rand'):
                v=np.mean([aux[t,s,m] for s in SEEDS],0)
                extra=f'{v[2]:.3f}|{v[3]:.4f}' if len(v)==4 else '—|—'
                diagnostics.append(f'|{t}|{m}|{int(v[0])}|{v[1]:.3f}|{extra}|')
        for a,b in itertools.combinations(METHODS[::-1],2):
            for i,metric in enumerate(('success_pp','return')):
                val=arr(t,a,i)-arr(t,b,i)
                seed=val.mean(1)
                lo,hi=np.quantile(counts@val.mean(0),[.025,.975])
                key=f'{t}/{a}-{b}/{metric}'
                entries[key]=dict(mean=float(seed.mean()),lo=float(lo),hi=float(hi),seeds=seed.tolist())
                series=' / '.join(f'{u:+.4f}' for u in seed)
                pairs.append(f'|{t}|{a}−{b}|{metric}|{seed.mean():+.4f}|[{lo:+.4f}, {hi:+.4f}]|{series}|—|—|')
    def gap(ab,t='OOD'):return entries[f'{t}/{ab}/success_pp']
    oracle=gap('Truth-TruthRand')
    g=gap('Wide-WideRand')
    if oracle['lo']<=0 or oracle['mean']<5:
        verdict='on hold · execution-value threshold for distance not met'
    elif g['mean']>=5 and min(g['lo'],*g['seeds'],gap('Wide-Narrow')['lo'])>0 and gap('Wide-Narrow','ID')['mean']>=-5:
        verdict='candidate for distance information in public reactions and range-expansion effect'
    elif g['hi']<5:verdict='below threshold · assignment effect under the practical size'
    else:verdict='on hold · threshold for distance information and range-expansion effect not met'
    lines=['# E305 · Push Bar distance discrimination and reference-data range','',verdict,'',
        'The primary contrast is OOD Wide−WideRand. Per-attempt scores cover only those attempting; cumulative values include all. [All episodes](E305/episodes.md) · [Paired differences](E305/contrasts.md)','',
        description,'','Learned policies [mixed · includes heuristic]. The Truth·Rand families are [ground-truth reference] diagnostics. After averaging fixed seeds, 10,000 pair resamples per split, 95% intervals.']
    for t in SPLITS:
        for ab in ('Truth-TruthRand','Wide-WideRand','Narrow-NarrowRand','Wide-Narrow','Wide-Guided','Wide-DPT','Wide-ASTEROID'):
            v=gap(ab,t)
            lines.append(f"- {t} {ab} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    lines+=['',*table,'','[ground-truth reference] Auxiliary metrics were computed on pairs where both worlds failed first. [heuristic] Ties in |z| rank were counted as half.','',*diagnostics,'','Local W&B eval ID·OOD/cumulative_success and cumulative_return.']
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E305',lines,verdict,paths(),lambda:jobs)
    log(verdict)
