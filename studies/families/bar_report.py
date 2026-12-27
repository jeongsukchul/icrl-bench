from bar_job import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E301-*.npz'))==set(paths())
    rules=PLAN.read_text().split('## Data and rules')[1].split('## Judgment')[0].strip()
    data={}
    jobs=[]
    curves=['# E301 · K2 all episodes · all methods [mixed · includes heuristic]',rules,
        '|Split|Method|Seed|k|Attempts|Attempt success rate %|Attempt Return|Cumulative success rate %|Cumulative Return|Mean Cost|Violation rate|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for s,m in itertools.product(SEEDS,METHODS):
        rows=[{},{}]
        fam='Joint' if m in ('Guided','Sham') else m
        for sp in SPLITS:
            with np.load(dst(s,m,sp)) as b,np.load(D/(sp+'.npz')) as bank:
                assert b['seed']==s and b['split']==sp and b['method']==m
                assert b['manifest']==digest(D/'manifest.json') and b['model']==digest(D/f'{fam}-{s}.pt')
                assert b['bank']==digest(D/(sp+'.npz'))
                a=b['choice']
                z=b['estimate']
                assert a.shape==(256,2) and np.isfinite(z).all() and np.isfinite(b['gradient']).all()
                assert (a[:,0]>=0).all() and (a<13).all() and (a>=-1).all()
                active=a>=0
                ix=np.arange(256)[:,None]
                hit=bank['hit'][ix,a]&active
                assert np.array_equal(a[:,1]<0,hit[:,0])
                ret=bank['ret'][ix,a]*active
                succ=hit.cumsum(1)
                total=ret.cumsum(1)
                assert np.isfinite(total).all() and succ.max()<=1
                if m not in METHODS[:2]:
                    idx=np.abs(z[:,:,None]-GRID/.162).argmin(-1)
                    assert np.array_equal(idx[active],a[active])
                if m in ('Guided','Sham'):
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
        def pack(kind,curve):
            md,records=package('E301','Push context','FM',m,s,curve,K=2,H=500,history='retain',eval_seed=ES,
                       trials_per_split=256,rules=rules)
            md['job_type']=kind
            md['id']+=kind
            md['config'].update(attempt=2,comparison_suite='push_context',comparison_variable='shared_dynamics_guidance',
                training_budget='1200 x 128',updates=1200)
            jobs.append((md,records))
        pack('eval',rows)
        if m==fam:
            train=read(D/f'{fam}-{s}.json')['logs']
            assert len(train)==24 and train[-1][0]==1200
            pack('train',[dict(update=u,loss=l,dynamics_loss=d) for u,l,d in train])
    def arr(sp,m,i):return np.stack([data[s,m,sp][i][:,1] for s in SEEDS])
    entries={}
    table=['|Split|Method|Success rate at attempt 1 %|Success rate within 2 attempts %|Cumulative Return|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|']
    pairs=['# E301 · Paired differences · all methods [mixed · includes heuristic]',rules,'|Split|Contrast|Metric|Mean|95% interval|52 / 53 / 54|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|---|']
    for k,sp in enumerate(SPLITS):
        ix=np.random.default_rng(2026640301+k).integers(256,size=(10000,256))
        for m in METHODS:
            first=np.mean([data[s,m,sp][0][:,0].mean() for s in SEEDS])
            table.append(f'|{sp}|{m}|{first:.3f}|{arr(sp,m,0).mean():.3f}|{arr(sp,m,1).mean():.4f}|—|—|')
        for a,b in itertools.combinations(METHODS[::-1],2):
            if a=='Sham' and b=='Guided':a,b=b,a
            for i,metric in enumerate(('success_pp','return')):
                v=arr(sp,a,i)-arr(sp,b,i)
                lo,hi=np.quantile(v.mean(0)[ix].mean(1),[.025,.975])
                seed=v.mean(1)
                key=f'{sp}/{a}-{b}/{metric}'
                entries[key]=dict(mean=float(v.mean()),lo=float(lo),hi=float(hi),seeds=seed.tolist())
                series=' / '.join(f'{u:+.4f}' for u in seed)
                pairs.append(f'|{sp}|{a}−{b}|{metric}|{v.mean():+.4f}|[{lo:+.4f}, {hi:+.4f}]|{series}|—|—|')
    def gap(m,sp='OOD'):return entries[sp+'/Guided-'+m+'/success_pp']
    p=gap('FM')
    ok=p['mean']>=5 and p['lo']>0 and min(p['seeds'])>0 and gap('FM','ID')['mean']>=0 and min(gap(m)['lo'] for m in ('Joint','Sham'))>0
    verdict='combined-effect candidate · review on an independent task' if ok else 'below threshold · under the 5%p practical size' if p['hi']<5 else 'on hold · combined-effect threshold not met'
    lines=['# E301 · Push Bar joint context training and observation-based correction','',verdict,'',
        '[First attempt invalidated and recovered](E301/attempts.md). A controlled experiment using the SCOUT simulator. Not a direct reproduction of the original paper or of user-provided numbers. Per-attempt results cover only those attempting, and cumulative values are relative to all worlds.',
        'Training seeds 52·53·54. Evaluation noise 2026630301+training seed, plus 1000 for OOD. [All episodes](E301/episodes.md) · [All paired differences](E301/contrasts.md)','',
        rules,'','All methods [mixed · includes heuristic]','',*table,'','10,000 paired resamples of worlds after averaging fixed training seeds. OOD difference in success rate within 2 attempts and 95% intervals.']
    for m in ('FM','Joint','Sham','DPT','ASTEROID'):
        v=gap(m)
        lines.append(f"- Guided−{m} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    lines.append('Training: update, loss, dynamics_loss in local W&B train. Evaluation: ID·OOD/cumulative_success and cumulative_return in eval.')
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E301',lines,verdict,paths(),lambda:jobs)
    log(verdict)
