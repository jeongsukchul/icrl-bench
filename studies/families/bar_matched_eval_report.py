from bar_matched import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E306-*.npz'))==set(paths())
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    data={};jobs=[];stats={}
    curves=['# E306 · All episodes · all policies [mixed · includes heuristic], Truth [ground-truth reference]',desc,'',
      '|Split|Method|Seed|k|Attempts|Attempt success rate %|Attempt Return|Cumulative success rate %|Cumulative Return|Mean Cost|Violation rate|',
      '|---|---|---|---|---|---|---|---|---|---|---|']
    budget=['|Method|Seed|Labels|Student transitions|Loss samples|Second queries|Training seconds|','|---|---|---|---|---|---|---|']
    def pack(m,s,kind,rows):
        md,records=package('E306','Push matched','DPT',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                           trials_per_split=256,rules=desc)
        md['job_type']=kind
        md['id']+=kind
        md['config'].update(comparison_suite='push_matched',comparison_variable='decision_rule',
            training_budget='384 labels, 1200x128' if family(m) in FITS else '384 references' if m=='Nearest' else 'privileged',
            updates=1200 if family(m) in FITS else 0)
        jobs.append((md,records))
    with np.load(D/'train.npz') as b:lab=label(b['z']);ref=b['y'][:,6]
    for s in SEEDS:
        for fam in FITS:
            h=read(D/f'{fam}-{s}.json')
            stats[s,fam]=h
            assert h['labels']==384 and h['draws']==153600 and h['schedule']==stats[s,'DPT']['schedule']
            assert h['student']==(768 if fam=='ASTEROID' else 0)
            hist=np.array(h['history'])
            if fam=='ASTEROID':
                assert hist.shape==(3,384) and np.array_equal(hist[0],lab) and hist.min()>=0 and hist.max()<13
            else:
                assert hist.shape==(1,384) and (hist==6).all() and h['second']==stats[s,'DPT']['second']
            assert len(h['logs'])==24 and h['logs'][-1][0]==1200
            budget.append(f"|{fam}|{s}|384|{h['student']}|153600|{h['second']}|{h['seconds']:.2f}|")
            pack(fam,s,'train',[dict(update=u,loss=l) for u,l in h['logs']])
        for m in METHODS:
            rows=[{},{}]
            for sp in SPLITS:
                with np.load(dst(s,m,sp)) as b,np.load(D/(sp+'.npz')) as bank:
                    assert b['seed']==s and b['method']==m and b['split']==sp
                    assert b['model']==digest(source(s,m,sp)) and b['manifest']==digest(D/'manifest.json')
                    assert b['bank']==digest(D/(sp+'.npz')) and np.array_equal(b['world'],bank['seed'])
                    a=b['choice'];z=b['samples']
                    assert a.shape==(256,2) and (a[:,0]==6).all() and (a<13).all() and (a>=-1).all()
                    active=a>=0
                    assert np.array_equal(active,b['active']) and np.array_equal(~active[:,1],bank['hit'][:,6])
                    valid=active[:,1]
                    assert np.isfinite(z).all()
                    if m not in ('ASTEROID','DPT'):
                        if m=='Truth':pred=label(bank['z'])
                        elif m=='Nearest':
                            diff=(ref[None]-bank['y'][:,None,6])/[.2,.2,1,1]
                            pred=lab[(diff**2).sum(2).argmin(1)]
                        elif m in ('FMMode','GaussianMode'):pred=mode(z)
                        elif m=='FMMean':pred=label(z.mean(1))
                        else:pred=label(z[:,0])
                        np.testing.assert_array_equal(pred[valid],a[valid,1])
                    if m in ('FMOne','FMMean'):
                        with np.load(dst(s,'FMMode',sp)) as other:np.testing.assert_array_equal(other['samples'],z)
                    p=dist(a)
                    hit=np.einsum('nka,na->nk',p,bank['hit'])
                    ret=np.einsum('nka,na->nk',p,bank['ret'])
                    np.testing.assert_array_equal(b['success'],hit)
                    np.testing.assert_allclose(b['returns'],ret)
                    succ=100*hit.cumsum(1)
                    total=ret.cumsum(1)
                    rand=100*np.einsum('nka,na->n',randomize(p),bank['hit'])
                    data[s,m,sp]=np.stack([succ[:,1],total[:,1],succ[:,1]-rand,succ[:,0]],1)
                    for k in range(2):
                        h=active[:,k]
                        score,ok=ret[h,k].mean(),100*hit[h,k].mean()
                        r,sr=total[:,k].mean(),succ[:,k].mean()
                        rows[k].update({sp+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=h.sum(),success=ok,
                            **{'return':score},cumulative_success=sr,cumulative_return=r).items()})
                        curves.append(f'|{sp}|{m}|{s}|{k+1}|{h.sum()}|{ok:.3f}|{score:.4f}|{sr:.3f}|{r:.4f}|—|—|')
            pack(m,s,'eval',rows)
    entries={}
    table=['|Split|Method|Success rate at attempt 1 %|Success rate within 2 attempts %|Cumulative Return|Mean Cost|Violation rate|Assignment gain %p|','|---|---|---|---|---|---|---|---|']
    pairs=['# E306 · Paired differences · all policies [mixed · includes heuristic], Truth and assignment diagnostics [ground-truth reference]',desc,'',
           '|Split|Contrast|Metric|Mean|95% interval|52 / 53 / 54|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|---|']
    for j,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027050306+j).integers(128,size=(10000,128))
        counts=np.stack([np.bincount(v,minlength=128) for v in ix])/128
        by={m:np.stack([data[s,m,t] for s in SEEDS]).reshape(3,128,2,4).mean(2) for m in METHODS}
        def add(key,metric,v):
            seed=v.mean(1)
            lo,hi=np.quantile(counts@v.mean(0),[.025,.975])
            entries[f'{t}/{key}/{metric}']=dict(mean=float(seed.mean()),lo=float(lo),hi=float(hi),seeds=seed.tolist())
            series=' / '.join(f'{u:+.4f}' for u in seed)
            pairs.append(f'|{t}|{key}|{metric}|{seed.mean():+.4f}|[{lo:+.4f}, {hi:+.4f}]|{series}|—|—|')
        for m,v in by.items():
            sr,r,g,first=v.mean((0,1))
            table.append(f'|{t}|{m}|{first:.3f}|{sr:.3f}|{r:.4f}|—|—|{g:+.3f}|')
            add(m,'assignment',v[:,:,2])
        for a,b in itertools.combinations(METHODS[::-1],2):
            for i,metric in enumerate(('success_pp','return')):add(a+'-'+b,metric,by[a][:,:,i]-by[b][:,:,i])
    def gap(b,t='OOD'):return entries[f'{t}/FMMode-{b}/success_pp']
    g=gap('DPT'); oracle=entries['OOD/Truth/assignment']
    if oracle['mean']<5 or oracle['lo']<=0:verdict='on hold · too few identification opportunities within the same range'
    elif g['mean']>=5 and gap('DPT','ID')['mean']>=0 and min(g['lo'],*g['seeds'],entries['OOD/FMMode/assignment']['lo'],
            *[gap(m)['lo'] for m in ('Point','FMMean','GaussianMode','ASTEROID')])>0:verdict='distribution decision-value candidate'
    elif g['hi']<5:verdict='below threshold · under the practical size versus direct action'
    else:verdict='on hold · distribution decision-value threshold not met'
    lines=['# E306 · Push Bar continuous distance and identical supervision','',verdict,'',
         'The primary contrast is OOD FMMode−DPT. [All episodes](E306/episodes.md) · [Paired differences](E306/contrasts.md)',
         'Per-attempt values are relative to those attempting; cumulative values are relative to all. After averaging fixed seeds, 128 pairs per split were paired-resampled 10,000 times.','',desc,'',
         'All policies [mixed · includes heuristic]; Truth and assignment diagnostics are [ground-truth reference].','',*table,'']
    for t in SPLITS:
        for m in ('DPT','ASTEROID','Point','GaussianMode','FMMean','FMOne','Nearest'):
            v=gap(m,t)
            lines.append(f"- {t} FMMode−{m} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    lines+=['',*budget,'','Local W&B train/update and loss, eval ID·OOD/cumulative_success and cumulative_return.']
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E306',lines,verdict,paths(),lambda:jobs)
    log(verdict)
