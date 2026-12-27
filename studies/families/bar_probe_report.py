from bar_probe import *
from shape_publish import package,report

def decision(r):
    h=r['OOD/primary']
    u,v=np.array(h['seeds']).reshape(2,3).mean(1)
    if h['mean']>=5 and min(h['lo'],u,v,r['OOD/L5']['mean'],r['OOD/L7']['mean'],r['ID/primary']['mean'])>0:
        return 'supported · first-contact match effect on fixed history'
    if h['hi']<5:return 'rejected · first-contact match effect of 5%p or more'
    return 'on hold · first-contact match verdict threshold not met'

def publish():
    verify()
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    rules='All policies [mixed · includes heuristic]. [ground-truth reference] Simulator geometry used. ID·OOD alone denote center 6; a trailing number is the contact cell. Per-attempt values are relative to those attempting; cumulative values are relative to all worlds.'
    curves=['# E316 · All episodes',rules,desc,'','|Split|Method|Seed|k|Attempts|Success rate %|Return|Cumulative success rate %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E316 · Paired contrasts',rules,desc,'','|Split|Contrast|Mean|95% interval|78 / 79 / 80 / 81 / 82 / 83|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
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
            assert ('V100' if s<81 else 'A6000') in str(b['name'])
            for m in ('Fix5','Fix7','Mix'):
                np.testing.assert_array_equal(b['Fix6_seen'],b[m+'_seen'])
            w,flags,rounds=[b[k] for k in ('batches','flags','rounds')]
            assert w.shape==flags.shape==rounds.shape==(1200,128)
            for m in METHODS:
                z=b[m+'_history']
                if m=='ASTEROID':
                    assert z.shape==(3,384) and z.min()>=0 and z.max()<=12
                    np.testing.assert_array_equal(z[0],lab)
                    n=1+np.arange(1200)//400
                else:
                    ids=[5,6,7] if m=='Mix' else [int(m[-1]) if m.startswith('Fix') else 6]
                    np.testing.assert_array_equal(z,np.repeat(np.array(ids)[:,None],384,axis=1))
                    n=np.full(1200,len(ids))
                assert bool(b[m+'_masked'])==(m not in ('DPT','ASTEROID'))
                j=z[(rounds*n[:,None]).astype(int),w]
                valid=~h[:,5:8].any(1)[w] if m.startswith('Fix') or m=='Mix' else ~h[w,j]
                seen=(flags&valid).sum(1)
                np.testing.assert_array_equal(seen,b[m+'_seen'])
                logs=b[m+'_logs'];pred=b[m+'_logits']
                assert logs.shape==(24,2) and logs[-1,0]==1200 and pred.shape==(3,512,13)
                assert np.isfinite(logs).all() and np.isfinite(pred).all()
                student=768 if m=='ASTEROID' else 0
                budget.append(f"|{s}|{m}|{student}|{seen.sum()}|{float(b[m+'_seconds']):.2f}|")
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                  for c in (5,6,7):
                    bank=banks[sp]
                    t=sp if c==6 else sp+str(c)
                    a=pred[c-5,pos*256:(pos+1)*256].argmax(1)
                    active=~bank['hit'][:,c]
                    def score(k):return np.stack([bank[k][:,c],active*bank[k][np.arange(256),a]],1)
                    hit=100.*score('hit');ret=score('ret')
                    data[sp,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                for kind,records in [('train',[dict(update=int(u),loss=l) for u,l in logs]),('eval',rows)]:
                    md,rec=package('E316','Push probe','ASTEROID',m,s,records,K=2,H=500,history='retain',eval_seed=ES,
                        trials_per_split=256,rules=desc,student=student,gpu=str(b['name']))
                    md['job_type']=kind
                    md['id']+=kind
                    md['config'].update(comparison_suite='push_probe',comparison_variable='train_by_eval_contact',training_budget='384 labels 1200x128',updates=1200)
                    jobs.append((md,rec))
    diagnostic=['|Split|Success-rate difference %p or _return cumulative difference|Mean|95% interval|V100 mean|A6000 mean|','|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027340316+pos).integers(128,size=(10000,128))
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
        for c in (5,6,7):
            for m in METHODS:
                v[m,c]=np.stack([data[t,c,s,m] for s in SEEDS]).reshape(6,128,2,3).mean(2)
                ok,r,first=v[m,c].mean((0,1))
                table.append(f'|{t} {c}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
            for m,n in itertools.combinations(METHODS[::-1],2):
                for j,key in enumerate(('success_pp','return')):add(f'{c}/{m}-{n}/{key}',v[m,c][:,:,j]-v[n,c][:,:,j])
        for j,suffix in enumerate(('','_return')):
            def val(m,c):return v[m,c][:,:,j]
            def fix(i,c):return val('Fix'+str(i),c)
            def L(c):return (fix(6,6)+fix(c,c)-fix(6,c)-fix(c,6))/2
            mix=sum(val('Mix',c) for c in (5,6,7))/3
            for key,x in [('L5',L(5)),('L7',L(7)),('primary',(L(5)+L(7))/2),
                          ('Mix-Fix6',mix-sum(fix(6,c) for c in (5,6,7))/3),
                          ('Mix-aligned',mix-sum(fix(c,c) for c in (5,6,7))/3),
                          ('DPTMask-DPT',val('DPTMask',6)-val('DPT',6))]:
                add(key+suffix,x,True)
    verdict=decision(stats)
    lines=['# E316 · Push Bar first-contact training/evaluation cross','',verdict,'',desc,'',rules,
        '[All episodes](E316/episodes.md) · [Paired contrasts](E316/contrasts.md)','',
        'The primary contrast is the mean of the center versus side match effects L5·L7. Mix contrasts are the three-position mean, and the DPTMask−DPT diagnostic is at the center. Six fixed seeds, 10,000 paired resamples of 128 pairs.','',
        *diagnostic,'',*table,'',*budget,'','W&B train/update·loss, eval ID·OOD/cumulative_success and cumulative_return.']
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E316',lines,verdict,paths(),lambda:jobs)
    log(verdict)
