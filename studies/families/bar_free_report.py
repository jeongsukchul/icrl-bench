from bar_free import *
from shape_publish import package,report

def decision(r,coverage):
    if min(coverage.values())<4:return 'on hold · insufficient first-action variation'
    h=r['OOD/primary']
    if h['mean']>=5 and min(h['lo'],r['ID/primary']['mean'],r['OOD/budget']['lo'],
                           r['OOD/DPTFirst/Near-DPTMask/success_pp']['mean'],
                           r['OOD/ASTEROIDFirst/Near-DPTMask/success_pp']['mean'])>0:
        return 'supported · follow-up performance advantage of Near under independent first policies'
    if h['hi']<5:return 'rejected · 5%p advantage of Near under independent first policies'
    return 'on hold · transfer threshold for independent first policies not met'

def publish():
    verify()
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    rules='All policies [mixed · includes heuristic]. [ground-truth reference] Simulator geometry used. The first policies DPTFirst·ASTEROIDFirst are from E316, and Own is the standalone E317 run. Per-attempt values are relative to those attempting; cumulative values are relative to all worlds.'
    curves=['# E318 · All episodes',rules,desc,'','|Split|Method|Seed|k|Attempts|Success rate %|Return|Cumulative success rate %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E318 · Paired contrasts',rules,desc,'','|Split|Contrast|Mean|95% interval|84 / 85 / 86 / 87 / 88 / 89|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    table=['|Split|Method|Success rate at attempt 1 %|Success rate within 2 attempts %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    contacts=['# E318 · First-contact distribution',rules,desc,'','|Split|First policy|Follow-up|Seed|Cells used|Counts for cells 0~12|','|---|---|---|---|---|---|']
    coverage={t+'/'+k:0 for t in SPLITS for k in CONDITIONS[:2]}
    banks={}
    for t in SPLITS:
        with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
    for s in SEEDS:
        with np.load(dst(s)) as b:
            assert b['seed']==s and b['signature']==digest(INPUT)
            assert ('V100' if s<87 else 'A6000') in str(b['name'])
            for e in (316,317):
                with np.load(source(e,s)) as a:
                    for m in (('DPT','ASTEROID') if e==316 else METHODS):
                        np.testing.assert_allclose(b[f'{e}_{m}_ref'],a[m+'_logits'][e-315],atol=1e-4,rtol=1e-5)
                        first=b[f'{e}_{m}_first']
                        assert first.shape==(512,13) and np.isfinite(first).all()
            for m in METHODS:
                pred=b[m+'_logits']
                assert pred.shape==(3,512,13) and np.isfinite(pred).all()
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                  for idx,c in enumerate(CONDITIONS):
                    bank=banks[sp]
                    t=sp+'/'+c
                    sl=slice(pos*256,(pos+1)*256)
                    firstkey=('316_DPT','316_ASTEROID','317_'+m)[idx]
                    j=b[firstkey+'_first'][sl].argmax(1)
                    np.testing.assert_array_equal(j[::2],j[1::2])
                    n=len(np.unique(j))
                    if idx<2 and m==METHODS[0]:coverage[t]+=int(n>=2)
                    contacts.append(f"|{sp}|{c}|{m}|{s}|{n}|{np.bincount(j,minlength=13).tolist()}|")
                    a=pred[idx,sl].argmax(1)
                    w=np.arange(256)
                    active=~bank['hit'][w,j]
                    assert active.any()
                    def score(k):return np.stack([bank[k][w,j],active*bank[k][w,a]],1)
                    hit=100.*score('hit');ret=score('ret')
                    data[sp,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                md,rec=package('E318','Push free','DPTMask',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                    trials_per_split=256,rules=desc,donor_seed=s-6,gpu=str(b['name']))
                md['job_type']='eval'
                md['id']+='eval'
                md['config'].update(comparison_suite='push_free',comparison_variable='first_policy',training_budget='frozen E316 and E317',updates=0)
                jobs.append((md,rec))
    diagnostic=['|Split|Success-rate difference %p or _return cumulative difference|Mean|95% interval|V100 mean|A6000 mean|','|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027410318+pos).integers(128,size=(10000,128))
        counts=np.stack([np.bincount(v,minlength=128) for v in ix])/128
        def add(k,x,diag=False):
            seeds=x.mean(1)
            avg=float(x.mean())
            lo,hi=np.percentile(counts@x.mean(0),[2.5,97.5])
            stats[t+'/'+k]=dict(mean=avg,seeds=seeds.tolist(),lo=float(lo),hi=float(hi))
            series=' / '.join(f'{u:+.3f}' for u in seeds)
            pairs.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{series}|—|—|')
            if diag:diagnostic.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{seeds[:3].mean():+.3f}|{seeds[3:].mean():+.3f}|')
        v={}
        for c in CONDITIONS:
            for m in METHODS:
                v[m,c]=np.stack([data[t,c,s,m] for s in SEEDS]).reshape(6,128,2,3).mean(2)
                ok,r,first=v[m,c].mean((0,1))
                table.append(f'|{t} {c}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
            for m,n in itertools.combinations(METHODS[::-1],2):
                for j,key in enumerate(('success_pp','return')):add(f'{c}/{m}-{n}/{key}',v[m,c][:,:,j]-v[n,c][:,:,j])
        for j,suffix in enumerate(('','_return')):
            def diff(a,b):return np.mean([v[a,c][:,:,j]-v[b,c][:,:,j] for c in CONDITIONS[:2]],axis=0)
            for key,m in [('primary','DPTMask'),('budget','Self'),('Near-Far','Far'),('Near-DPT','DPT'),
                          ('Near-ASTEROID','ASTEROID'),('Near-ASTEROIDMask','ASTEROIDMask')]:
                add(key+suffix,diff('Near',m),True)
            add('own'+suffix,v['Near','Own'][:,:,j]-v['DPTMask','Own'][:,:,j],True)
    verdict=decision(stats,coverage)
    lines=['# E318 · Follow-up action comparison under independent first policies','',verdict,'',desc,'',rules,
        '[All episodes](E318/episodes.md) · [Paired contrasts](E318/contrasts.md) · [First contact](E318/contacts.md)','',
        'primary is Near−DPTMask, budget is Near−Self. These are means over the two independent first policies, and own is the standalone E317 Near−DPTMask. Six fixed seeds, 10,000 paired resamples of 128 pairs.',
        'Number of seeds using at least two cells '+str(coverage),'',*diagnostic,'',*table,'','W&B eval ID·OOD/first policy/cumulative_success and cumulative_return.']
    (D/'contacts.md').write_text('\n'.join(contacts)+'\n')
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E318',lines,verdict,paths(),lambda:jobs)
    log(verdict)
