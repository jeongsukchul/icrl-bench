from bar_timing import *
from shape_publish import package,report

def decision(r,counts):
    if min(min(v[:2]) for v in counts.values())<60:
        return 'on hold · too few pairs per timing condition'
    i=r['OOD/I']
    if i['mean']>=10 and min(i['lo'],r['OOD/different']['lo'],r['ID/I']['mean'],np.mean(i['seeds'][:4]),np.mean(i['seeds'][4:]))>0:
        return 'supported · success gain of command history concentrated in timing-mismatched pairs'
    if i['hi']<10:return 'rejected · difference in command-history gain across timing conditions of 10%p or more'
    return 'on hold · difference in command-history gain across timing conditions inconclusive'

def secondary(r,counts):
    return counts['OOD'][2]>=60 and all(r['OOD/'+k]['mean']>=5 and r['OOD/'+k]['lo']>0 and r['ID/'+k]['mean']>0 for k in ('same','same-SwapCmd'))

def resampling(same,pos):
    rng=np.random.default_rng(2027750364+pos)
    weights=[]
    for mask in [np.ones_like(same),same,~same]:
        n=int(mask.sum())
        if not n:raise ValueError('empty stratum')
        draws=rng.integers(n,size=(10000,n))
        w=np.zeros((10000,len(same)))
        w[:,mask]=np.stack([np.bincount(v,minlength=n) for v in draws])/n
        weights.append(w)
    return weights

def publish():
    verify()
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    rules='All policies [mixed · includes heuristic]. [ground-truth reference] simulator geometry used. First contact at center 6 in both splits. Per-attempt values are relative to attempters, cumulative values to all worlds.'
    curves=['# E364 · All episodes',rules,desc,'','|Split|Method|Seed|k|Attempts|Success rate %|Return|Cumulative success rate %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E364 · Paired contrasts',rules,desc,'','|Split|Contrast|Mean|95% interval|90 / 91 / 92 / 93 / 94 / 95|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    table=['|Split|Method|Success rate at 1 episode %|Success rate within 2 episodes %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    counts={}; strata={}; arrays={}
    banks={}
    with np.load(INPUT) as datafile:
        swap=datafile['swap']
        for j,t in enumerate(SPLITS):
            with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
            same=datafile[t+'_same']; strata[t]=same
            eligible=same&~banks[t]['hit'][:,6].reshape(-1,2).any(1)
            np.testing.assert_array_equal(np.repeat(eligible,2),swap[j*512:(j+1)*512])
            counts[t]=[int(same.sum()),int((~same).sum()),int(eligible.sum())]
    for s in SEEDS:
        with np.load(dst(s)) as b,np.load(prev.dst(s)) as old:
            assert b['seed']==s and b['signature']==digest(INPUT)
            assert ('V100' if s<94 else 'A6000') in str(b['name'])
            for m in prev.METHODS:
                ref=old[m+'_logits'][0]
                np.testing.assert_allclose(ref,b[m+'_ref'],atol=1e-4,rtol=1e-5)
                np.testing.assert_array_equal(ref.argmax(1),b[m+'_ref'].argmax(1))
            np.testing.assert_array_equal(b['SwapAll_logits'],b['DPTMaskCmd_logits'][np.arange(1024)^swap.astype(int)])
            np.testing.assert_allclose(b['SwapCmd_logits'][~swap],b['DPTMaskCmd_logits'][~swap],atol=1e-4)
            for m in METHODS:
                pred=b[m+'_logits']
                assert pred.shape==(1024,13) and np.isfinite(pred).all()
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                  for c in (6,):
                    bank=banks[sp]
                    t=sp if c==6 else sp+str(c)
                    a=pred[pos*512:(pos+1)*512].argmax(1)
                    active=~bank['hit'][:,c]
                    def score(k):return np.stack([bank[k][:,c],active*bank[k][np.arange(512),a]],1)
                    hit=100.*score('hit');ret=score('ret')
                    arrays[f'{sp}_{s}_{m}']=np.c_[a,hit,ret,active]
                    data[sp,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                md,rec=package('E364','Push timing','DPT',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                    trials_per_split=512,rules=desc,gpu=str(b['name']),source='E363')
                md['job_type']='eval'
                md['config'].update(comparison_suite='push_timing',comparison_variable='timing_interaction',training_budget='frozen E363, 0 updates')
                jobs.append((md,rec))
    write(D/'outcomes.npz',**arrays)
    diag=['|Split|Contrast (%p or cumulative Return difference)|Mean|95% interval|V100|A6000|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        same=strata[t]
        all_w,eq_w,ne_w=resampling(same,pos)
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
            v[m]=np.stack([data[t,6,s,m] for s in SEEDS]).reshape(6,256,2,3).mean(2)
            ok,r,first=v[m].mean((0,1))
            table.append(f'|{t}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
        for j,suffix in enumerate(('','_return')):
            def gap(a,b):return v[a][:,:,j]-v[b][:,:,j]
            for m,n in itertools.combinations(METHODS[::-1],2):
                add(m+'-'+n+suffix,gap(m,n),all_w)
            delta=gap('DPTMaskCmd','DPTMask')
            add('overall'+suffix,delta,all_w,True)
            add('same'+suffix,delta[:,same],eq_w[:,same],True)
            add('different'+suffix,delta[:,~same],ne_w[:,~same],True)
            # Difference of two stratum means, bootstrap each within its stratum.
            k='I'+suffix
            seeds=delta[:,~same].mean(1)-delta[:,same].mean(1)
            avg=float(seeds.mean())
            lo,hi=np.percentile((ne_w-eq_w)@delta.mean(0),[2.5,97.5])
            stats[t+'/'+k]=dict(mean=avg,seeds=seeds.tolist(),lo=float(lo),hi=float(hi))
            series=' / '.join(f'{u:+.3f}' for u in seeds)
            pairs.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{series}|—|—|')
            diag.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{seeds[:4].mean():+.3f}|{seeds[4:].mean():+.3f}|—|—|')
            for n in ('SwapCmd','SwapAll','DPTMaskTime'):
                add('same-'+n+suffix,gap('DPTMaskCmd',n)[:,same],eq_w[:,same],True)
    verdict=decision(stats,counts)
    lines=['# E364 · Push Bar value of command history by timing condition','',verdict,'',desc,'',rules,
           '[All episodes](E364/episodes.md) · [Paired contrasts](E364/contrasts.md)','',
           'Timing-matched, mismatched and swappable pairs '+str(counts),
           'overall·same·different are DPTMaskCmd−DPTMask over all, matched and mismatched pairs. I is the primary contrast, mismatched minus matched. same-method is DPTMaskCmd minus that method on matched pairs. Six fixed seeds, 10,000 pair-level resamples.',
           'Pre-specified secondary criterion for added value under the timing-matched condition '+('pass' if secondary(stats,counts) else 'not met'),
           'The strata are post-hoc observed characteristics, not a causal effect of timing. [ground-truth reference] The two Swap conditions are diagnostic only.',
           '',*diag,'',*table,'','W&B eval ID·OOD/episode, cumulative_success, cumulative_return.']
    write(D/'counts.json',**counts)
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E364',lines,verdict,paths(),lambda:jobs)
    log(verdict)
