from bar_detail import *
from shape_publish import package,report

def decision(r,coverage):
    if min(coverage.values())<96 or r['OOD/real']['lo']<=0:
        return 'on hold · too few common failure pairs or insufficient actual match effect'
    h=r['OOD/primary']
    if h['mean']>=5 and min(h['lo'],r['OOD/L5']['mean'],r['OOD/L7']['mean'],r['ID/primary']['mean'])>0:
        return 'supported · detailed reactions contribute practically to the contact-match gain'
    if h['hi']<5:return 'rejected · 5%p contribution of detailed reactions to the contact-match gain'
    return 'on hold · contribution of detailed reactions to the contact-match gain uncertain'

def publish():
    verify()
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    rules='All policies [mixed · includes heuristic]. [ground-truth reference] Simulator geometry used. The order is split, observation condition, first-contact cell. Per-attempt values are relative to those attempting; cumulative values are relative to all worlds.'
    curves=['# E320 · All episodes',rules,desc,'','|Split|Method|Seed|k|Attempts|Success rate %|Return|Cumulative success rate %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E320 · Paired contrasts',rules,desc,'','|Split|Contrast|Mean|95% interval|78 / 79 / 80 / 81 / 82 / 83|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    table=['|Split|Method|Success rate at attempt 1 %|Success rate within 2 attempts %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    banks={};twins={};coverage={}
    for t in SPLITS:
        with np.load(D/(t+'.npz')) as b:
            banks[t]=dict(b)
            x=b['z']
            assert np.all(np.sign(x[::2])==np.sign(x[1::2]))
            assert np.all((abs(x)>=.625)==(np.arange(256)//2%2==1))
            np.testing.assert_array_equal(b['q'][::2],b['q'][1::2])
            eligible=~b['hit'][:,5:8].reshape(128,6).any(1)
            coverage[t]=int(eligible.sum())
            twins[t]=np.arange(256)^np.repeat(eligible,2).astype(int)
    for s in SEEDS:
        with np.load(dst(s)) as b,np.load(source(316,s)) as orig:
            assert b['seed']==s and b['signature']==digest(INPUT)
            assert ('V100' if s<81 else 'A6000') in str(b['name'])
            for m in METHODS:
                np.testing.assert_allclose(b[m+'_ref'],orig[m+'_logits'],rtol=1e-5,atol=1e-4)
                pred=b[m+'_logits']
                assert pred.shape==(3,512,13) and np.isfinite(pred).all()
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                  for cond,c in itertools.product(CONDITIONS,(5,6,7)):
                    bank=banks[sp]
                    t=f'{sp}/{cond}/{c}'
                    a=pred[c-5,pos*256:(pos+1)*256].argmax(1)
                    active=~bank['hit'][:,c]
                    def score(k):
                        w=np.arange(256)
                        act=bank[k][w,a].astype(float)
                        if cond=='Random':act=(act+bank[k][w,a[twins[sp]]])/2
                        return np.stack([bank[k][:,c],active*act],1)
                    hit=100.*score('hit');ret=score('ret')
                    data[sp,cond,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                md,rec=package('E320','Push detail','Random',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                    trials_per_split=256,rules=desc,gpu=str(b['name']),eligible=coverage)
                md['job_type']='eval'
                md['id']+='eval'
                md['config'].update(comparison_suite='push_detail',comparison_variable='paired_response',training_budget='frozen E316',updates=0)
                jobs.append((md,rec))
    assert len(data)==504
    diagnostic=['|Split|Success-rate difference %p or _return cumulative difference|Mean|95% interval|V100 mean|A6000 mean|','|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027470320+pos).integers(128,size=(10000,128))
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
        for cond,c in itertools.product(CONDITIONS,(5,6,7)):
            for m in METHODS:
                v[m,c,cond]=np.stack([data[t,cond,c,s,m] for s in SEEDS]).reshape(6,128,2,3).mean(2)
                ok,r,first=v[m,c,cond].mean((0,1))
                table.append(f'|{t} {cond} {c}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
            for m,n in itertools.combinations(METHODS[::-1],2):
                for j,key in enumerate(('success_pp','return')):
                    add(f'{cond}/{c}/{m}-{n}/{key}',v[m,c,cond][:,:,j]-v[n,c,cond][:,:,j])
        for j,suffix in enumerate(('','_return')):
            def val(m,c,k):return v[m,c,k][:,:,j]
            def gain(m,c):return val(m,c,'Real')-val(m,c,'Random')
            def L(c,k):
                def fix(i,a):return val('Fix'+str(i),a,k)
                return (fix(6,6)+fix(c,c)-fix(6,c)-fix(c,6))/2
            real=(L(5,'Real')+L(7,'Real'))/2
            random=(L(5,'Random')+L(7,'Random'))/2
            for k,x in [('primary',real-random),('real',real),('residual',random),
                        ('L5',L(5,'Real')-L(5,'Random')),('L7',L(7,'Real')-L(7,'Random')),
                        ('aligned',sum(gain('Fix'+str(c),c) for c in (5,6,7))/3)]:
                add(k+suffix,x,True)
            for m in METHODS:
                for c in (5,6,7):add(f'gain/{m}/{c}'+suffix,gain(m,c))
                add(f'gain/{m}'+suffix,sum(gain(m,c) for c in (5,6,7))/3,True)
    verdict=decision(stats,coverage)
    lines=['# E320 · First-contact match effect and detailed reactions','',verdict,'',desc,'',rules,
        '[All episodes](E320/episodes.md) · [Paired contrasts](E320/contrasts.md)','',
        f'Swappable geometry pairs {coverage}. real and residual are the training/evaluation position-match effects under Real and Random, primary is their difference, L5 and L7 are the differences on each side. gain is Real−Random, aligned is the mean gain of Fix matched to each position. 6 fixed seeds, 10,000 resamples of geometry pairs.',
        *diagnostic,'',*table,'','W&B eval ID·OOD/condition/cell/cumulative_success and cumulative_return.']
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E320',lines,verdict,paths(),lambda:jobs)
    log(verdict)
