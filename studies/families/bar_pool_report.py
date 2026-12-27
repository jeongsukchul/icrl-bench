from bar_pool import *
from shape_publish import package,report

def decision(r):
    def avg(k):return r['OOD/'+k]['mean']
    g=r['OOD/online']
    if g['mean']<5 or g['lo']<=0:return 'on hold · threshold for reproducing the original drop not met'
    h=r['OOD/primary']
    u,v=np.array(h['seeds']).reshape(2,3).mean(1)
    if min(h['lo'],u,v,avg('A-C'),avg('B-D'))>0:return 'supported · collection loss first'
    if max(h['hi'],u,v,-avg('A-B'),-avg('C-D'))<0:return 'supported · input loss first'
    return 'on hold · distinction between collection and input loss uncertain'

def publish():
    verify()
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    rules='All policies [mixed · includes heuristic]. [ground-truth reference] Simulator geometry used. Per-attempt values are relative to those attempting; cumulative values are relative to all worlds.'
    curves=['# E315 · All episodes',rules,desc,'','|Split|Method|Seed|k|Attempts|Success rate %|Return|Cumulative success rate %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E315 · Paired contrasts',rules,desc,'','|Split|Contrast|Mean|95% interval|72 / 73 / 74 / 75 / 76 / 77|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    table=['|Split|Method|Success rate at attempt 1 %|Success rate within 2 attempts %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    budget=['|Seed|Method|New Student transitions|Second-query exposures|Training seconds|','|---|---|---|---|---|']
    banks={}
    for t in SPLITS:
        with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
    with np.load(src.D/'train.npz') as b:lab=label(b['z']);h=b['hit']
    for s in SEEDS:
        with np.load(dst(s)) as b:
            assert b['seed']==s and b['signature']==digest(INPUT)
            assert ('V100' if s<75 else 'A6000') in str(b['name'])
            for a,c in [('ASTEROID','MaskedOnFull'),('ASTEROIDMask','FullOnMasked'),('DPT','DPTMask')]:
                for field in ('history','seen'):np.testing.assert_array_equal(b[a+'_'+field],b[c+'_'+field])
            w,flags,rounds=[b[k] for k in ('batches','flags','rounds')]
            assert w.shape==flags.shape==rounds.shape==(1200,128)
            for m in METHODS:
                z=b[m+'_history']
                direct=m.startswith('DPT')
                assert z.shape==((1 if direct else 3),384) and z.min()>=0 and z.max()<=12
                np.testing.assert_array_equal(z[0],np.full(384,6) if direct else lab)
                assert bool(b[m+'_masked'])==(m in ('ASTEROIDMask','MaskedOnFull','DPTMask'))
                if m=='ASTEROIDMask':assert all(np.unique(v).size==1 for v in z[1:])
                n=np.ones(1200,int) if direct else 1+np.arange(1200)//400
                j=z[(rounds*n[:,None]).astype(int),w]
                seen=(flags&~h[w,j]).sum(1)
                np.testing.assert_array_equal(seen,b[m+'_seen'])
                logs=b[m+'_logs'];pred=b[m+'_logits']
                assert logs.shape==(24,2) and logs[-1,0]==1200 and pred.shape==(512,13)
                assert np.isfinite(logs).all() and np.isfinite(pred).all()
                student=768 if m in ('ASTEROID','ASTEROIDMask') else 0
                budget.append(f"|{s}|{m}|{student}|{seen.sum()}|{float(b[m+'_seconds']):.2f}|")
                rows=[{},{}]
                for pos,t in enumerate(SPLITS):
                    bank=banks[t]
                    a=pred[pos*256:(pos+1)*256].argmax(1)
                    active=~bank['hit'][:,6]
                    def score(k):return np.stack([bank[k][:,6],active*bank[k][np.arange(256),a]],1)
                    hit=100.*score('hit');ret=score('ret')
                    data[t,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                for kind,records in [('train',[dict(update=int(u),loss=l) for u,l in logs]),('eval',rows)]:
                    md,rec=package('E315','Push pool','ASTEROID',m,s,records,K=2,H=500,history='retain',eval_seed=ES,
                        trials_per_split=256,rules=desc,student=student,gpu=str(b['name']))
                    md['job_type']=kind
                    md['id']+=kind
                    md['config'].update(comparison_suite='push_pool',comparison_variable='collector_by_learner',training_budget='384 labels 1200x128',updates=1200)
                    jobs.append((md,rec))
    diagnostic=['|Split|Success-rate difference %p|Mean|95% interval|V100 mean|A6000 mean|','|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027310315+pos).integers(128,size=(10000,128))
        counts=np.stack([np.bincount(v,minlength=128) for v in ix])/128
        by={m:np.stack([data[t,s,m] for s in SEEDS]).reshape(6,128,2,3).mean(2) for m in METHODS}
        def add(k,x,diag=False):
            seeds=x.mean(1)
            avg=float(x.mean())
            lo,hi=np.percentile(counts@x.mean(0),[2.5,97.5])
            stats[t+'/'+k]=dict(mean=avg,seeds=seeds.tolist(),lo=float(lo),hi=float(hi))
            series=' / '.join(f'{u:+.3f}' for u in seeds)
            pairs.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{series}|—|—|')
            if diag:diagnostic.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{seeds[:3].mean():+.3f}|{seeds[3:].mean():+.3f}|')
        for m,v in by.items():
            ok,r,first=v.mean((0,1))
            table.append(f'|{t}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
        for m,n in itertools.combinations(METHODS[::-1],2):
            for j,key in enumerate(('success_pp','return')):add(m+'-'+n+'/'+key,by[m][:,:,j]-by[n][:,:,j])
        a,d,b,c,p,q=[by[m][:,:,0] for m in METHODS]
        lc=((a-c)+(b-d))/2
        li=((a-b)+(c-d))/2
        np.testing.assert_array_equal(lc+li,a-d)
        np.testing.assert_array_equal(lc-li,b-c)
        for key,v in [('online',a-d),('collection',lc),('input',li),('primary',b-c),('A-C',a-c),('B-D',b-d),('A-B',a-b),('C-D',c-d),('DPTMask-DPT',q-p)]:
            add(key,v,True)
    verdict=decision(stats)
    lines=['# E315 · Push Bar Student history and training input','',verdict,'',desc,'',rules,
        '[All episodes](E315/episodes.md) · [Paired contrasts](E315/contrasts.md)','',
        'online=A−D. [heuristic] collection and input are obtained by tie-averaging the two orders. Primary contrast primary=B−C=collection−input. Six fixed seeds, 10,000 paired resamples of 128 pairs.','',
        *diagnostic,'',*table,'',*budget,'','W&B train/update·loss, eval ID·OOD/cumulative_success and cumulative_return.']
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E315',lines,verdict,paths(),lambda:jobs)
    log(verdict)
