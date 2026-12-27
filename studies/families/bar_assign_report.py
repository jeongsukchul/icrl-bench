from bar_assign import *
from shape_publish import package,report

def decision(stats,coverage):
    r=stats['OOD/primary']
    if coverage<4:return 'on hold · insufficient first-contact variation'
    if r['mean']>=5 and min(r['lo'],stats['ID/primary']['mean'],stats['OOD/fixed']['mean'])>0:
        return 'supported · per-geometry first-contact assignment effect in DPTMask'
    if r['hi']<5:return 'rejected · 5%p gain from per-geometry assignment in DPTMask'
    return 'on hold · per-geometry first-contact assignment threshold not met'

def publish():
    verify()
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    curves=['# E319 · All episodes',desc,'|Split|Method|Seed|k|Attempts or expected value|Success rate %|Return|Cumulative success rate %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E319 · Paired contrasts',desc,'|Split|Contrast|Mean|95% interval|84 / 85 / 86 / 87 / 88 / 89|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    contacts=['# E319 · First contact',desc,'|Split|First policy|Follow-up|Seed|Cells used|Counts for cells 0~12|','|---|---|---|---|---|---|']
    table=['|Split|Method|Success rate at attempt 1 %|Success rate within 2 attempts %|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|']
    stats={};jobs=[];mats={};summary={};coverage=0
    banks={}
    for t in SPLITS:
        with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
    with np.load(TRAIN) as dev:trainhit=dev['hit']
    def record(m,s,rows,kind,gpu):
        md,rec=package('E319','Push assignment','LearnMatched',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
            trials_per_split=256,rules=desc,donor_seed=s-6,gpu=gpu)
        md['job_type']=kind
        md['id']+=kind
        md['config'].update(comparison_suite='push_assign',comparison_variable='assignment',training_budget='E318 ID, 400 x 128 per selector; frozen responders',updates=400 if kind=='train' else 0)
        jobs.append((md,rec))
    for s in SEEDS:
        with np.load(dst(s)) as b,np.load(fitfile(s)) as fit:
            for f,srcfile in ((fit,TRAIN),(b,INPUT)):
                assert f['seed']==s and f['signature']==digest(srcfile)
                assert ('V100' if s<87 else 'A6000') in str(f['name'])
            for e in (316,317):
                with np.load(source(e,s)) as a:
                    for m in (('DPT','ASTEROID') if e==316 else METHODS):
                        np.testing.assert_allclose(b[f'{e}_{m}_ref'],a[m+'_logits'][e-315],atol=1e-4,rtol=1e-5)
                        first=b[f'{e}_{m}_first']
                        assert first.shape==(512,13) and np.isfinite(first).all()
            for m in METHODS:
                losses=fit[m+'_loss']
                assert losses.shape==(400,) and np.isfinite(losses).all()
                record(m,s,[dict(update=i+1,loss=float(losses[i])) for i in range(9,400,10)],'train',str(fit['name']))
                label=trainhit | np.take_along_axis(trainhit,fit[m+'_logits'].argmax(2),axis=1)
                np.testing.assert_array_equal(label,fit[m+'_labels'])
                pred=b[m+'_logits']
                assert pred.shape==(512,13,13) and np.isfinite(pred).all()
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                    bank=banks[sp]
                    sl=slice(pos*256,(pos+1)*256)
                    picks={c:b[k][sl].argmax(1) for c,k in zip((*DONORS,'Own'),('316_DPT_first','316_ASTEROID_first',m+'_choice','317_'+m+'_first'))}
                    picks['Fixed']=np.full(256,label.mean(0).argmax())
                    active=~bank['hit']
                    a=pred[sl].argmax(2)
                    def score(k):return np.stack((bank[k],active*np.take_along_axis(bank[k],a,1)),axis=2)
                    hits=100.*score('hit');rets=score('ret')
                    vals=np.stack((hits.sum(2),rets.sum(2),hits[:,:,0]),axis=2)
                    # Matrix (receiver pair, source pair). Diagonal uses the actual assignment.
                    v=vals.reshape(128,2,13,3).mean(1)
                    for c,j in picks.items():
                        np.testing.assert_array_equal(j[::2],j[1::2])
                        n=len(np.unique(j))
                        if sp=='OOD' and c=='Learn' and m=='DPTMask':coverage+=int(n>=2)
                        contacts.append(f"|{sp}|{c}|{m}|{s}|{n}|{np.bincount(j,minlength=13).tolist()}|")
                        mats[sp,s,m,c]=v[:,j[::2],:]
                    for c in CONDITIONS:
                        t=sp+'/'+c
                        j=picks[c.removesuffix('Matched')]
                        w=np.eye(13)[j]
                        if c.endswith('Matched'):w=np.broadcast_to(w.mean(0),w.shape)
                        counts=[256.,float((w*active).sum())]
                        summary[sp,s,m,c]=np.einsum('ij,ijk->k',w,vals)/256
                        for k in range(2):
                            assert counts[k]>0
                            ok=(hits[:,:,k]*w).sum()/counts[k];r=(rets[:,:,k]*w).sum()/counts[k]
                            total=(rets[:,:,:k+1].sum(2)*w).sum()/256;suc=(hits[:,:,:k+1].sum(2)*w).sum()/256
                            rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=counts[k],success=ok,**{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                            curves.append(f'|{t}|{m}|{s}|{k+1}|{counts[k]:.3f}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                record(m,s,rows,'eval',str(b['name']))
    assert len(summary)==672
    diag=['|Split|Success-rate difference %p or cumulative Return difference|Mean|95% interval|','|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027440319+pos).integers(128,size=(10000,128))
        counts=np.stack([np.bincount(z,minlength=128) for z in ix])/128
        def val(m,c):return np.stack([summary[t,s,m,c] for s in SEEDS])
        def mat(m,c):
            raw=np.stack([mats[t,s,m,c.removesuffix('Matched')] for s in SEEDS])
            if not c.endswith('Matched'):raw=np.broadcast_to(raw[:,np.arange(128),np.arange(128)][:,:,None],raw.shape)
            np.testing.assert_allclose(raw.mean((1,2)),val(m,c),atol=1e-8)
            return raw
        def add(key,x,important=False):
            for j,suf in enumerate(['','_return','_first_pp']):
                v=x[:,:,:,j]
                seeds=v.mean((1,2))
                boot=np.sum((counts@v.mean(0))*counts,axis=1)
                lo,hi=np.percentile(boot,[2.5,97.5])
                stats[t+'/'+key+suf]=dict(mean=float(seeds.mean()),seeds=seeds.tolist(),lo=float(lo),hi=float(hi))
                series=' / '.join(f'{u:+.3f}' for u in seeds)
                row=f'|{t}|{key+suf}|{seeds.mean():+.3f}|[{lo:+.3f}, {hi:+.3f}]|'
                pairs.append(row+series+'|—|—|')
                if important:diag.append(row)
        for c in CONDITIONS:
            for m in METHODS:
                ok,r,first=val(m,c).mean(0)
                table.append(f'|{t} {c}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
        for m in METHODS:
            for c in DONORS:
                key='primary' if (m,c)==('DPTMask','Learn') else m+'/'+c
                add(key,mat(m,c)-mat(m,c+'Matched'),m=='DPTMask')
            add('fixed' if m=='DPTMask' else m+'/fixed',mat(m,'Learn')-mat(m,'Fixed'),m=='DPTMask')
        for m in ('DPT','ASTEROID'):
            for c in ('Learn','Own'):add('DPTMaskLearn-'+m+c,mat('DPTMask','Learn')-mat(m,c))
    verdict=decision(stats,coverage)
    lines=['# E319 · Observation-dependent first-contact assignment','',verdict,'',desc,'',
        '[All episodes](E319/episodes.md) · [Paired contrasts](E319/contrasts.md) · [First contact](E319/contacts.md)','',
        f'primary is Learn−LearnMatched, fixed is Learn−Fixed, and imitation policies are each differenced against their own Matched. Follow-up DPTMask. OOD seeds using at least two cells {coverage}/6. Fixed seeds, 10,000 paired resamples of 128 geometry pairs. _first_pp is the first-attempt success-rate difference.',
        *diag,'',*table,'','W&B train loss, eval ID·OOD/condition/cumulative_success and cumulative_return.']
    guard()
    write(D/'statistics.json',**stats)
    for name,body in [('contacts',contacts),('episodes',curves),('contrasts',pairs)]:
        (D/(name+'.md')).write_text('\n'.join(body)+'\n')
    jobs.sort(key=lambda z:z[0]['job_type'])
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E319',lines,verdict,paths(),lambda:jobs)
    log(verdict)
