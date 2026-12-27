from bar_mask import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E314-*.npz'))==set(paths())
    desc=PLAN.read_text().split('## Data and rules')[1].split('## Verdict')[0].strip()
    data={};jobs=[];stats={}
    curves=['# E314 · All episodes · all policies [mixed · includes heuristic], Truth [ground-truth reference]',desc,'',
      '|Split|Method|Seed|k|Attempts|Attempt success rate %|Attempt Return|Cumulative success rate %|Cumulative Return|Mean Cost|Violation rate|',
      '|---|---|---|---|---|---|---|---|---|---|---|']
    budget=['|Method|Seed|Labels|Student transitions|Loss samples|Second queries|Training seconds|','|---|---|---|---|---|---|---|']
    def pack(m,s,kind,rows):
        md,records=package('E314','Push mask','DPT',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                           trials_per_split=256,rules=desc)
        md['config']['attempt']=2 if m.endswith('Mask') else 1
        md['job_type']=kind
        md['id']+=kind
        md['config'].update(comparison_suite='push_mask',comparison_variable='geometry_input',
            training_budget='384 labels, 1200x128' if m.endswith('Mask') else '384 references' if m.startswith('Nearest') else 'privileged' if m=='Truth' else 'E306 frozen',
            updates=1200 if m.endswith('Mask') else 0)
        jobs.append((md,records))
    with np.load(src.D/'train.npz') as b:refq=b['q'];lab=label(b['z']);ref=b['y'][:,6]
    for s in SEEDS:
        for fam in FITS:
            h=read(D/f'{fam}Mask-{s}.json')
            old=read(src.D/f'{fam}-{s}.json')
            assert h['schedule']==old['schedule']
            if fam!='ASTEROID':assert h['second']==old['second'] and h['history']==old['history']
            stats[s,fam]=h
            assert h['labels']==384 and h['draws']==153600 and h['schedule']==stats[s,'DPT']['schedule']
            assert h['student']==(768 if fam=='ASTEROID' else 0)
            hist=np.array(h['history'])
            if fam=='ASTEROID':
                assert hist.shape==(3,384) and np.array_equal(hist[0],lab) and hist.min()>=0 and hist.max()<13
            else:
                assert hist.shape==(1,384) and (hist==6).all() and h['second']==stats[s,'DPT']['second']
            assert len(h['logs'])==24 and h['logs'][-1][0]==1200
            budget.append(f"|{fam}Mask|{s}|384|{h['student']}|153600|{h['second']}|{h['seconds']:.2f}|")
            pack(fam+'Mask',s,'train',[dict(update=u,loss=l) for u,l in h['logs']])
        for m in METHODS:
            rows=[{},{}]
            for sp in SPLITS:
                with np.load(dst(s,m,sp)) as b,np.load(D/(sp+'.npz')) as bank:
                    assert b['seed']==s and b['method']==m and b['split']==sp
                    assert b['model']==digest(source(s,m,sp)) and b['manifest']==digest(D/'manifest.json' if m.endswith('Mask') else D/'attempt1/manifest.json')
                    assert b['bank']==digest(D/(sp+'.npz')) and np.array_equal(b['world'],bank['seed'])
                    a=b['choice'];z=b['samples']
                    assert a.shape==(256,2) and (a[:,0]==6).all() and (a<13).all() and (a>=-1).all()
                    active=a>=0
                    assert np.array_equal(active,b['active']) and np.array_equal(~active[:,1],bank['hit'][:,6])
                    valid=active[:,1]
                    assert np.isfinite(z).all()
                    key=m[:-4] if m.endswith('Mask') else m
                    assert b['replay']==18 and bool(b['masked'])==(key!=m)
                    if key!=m:assert not b['geometry'].any()
                    else:np.testing.assert_allclose(b['geometry'],(bank['q']-[0,.65,0])/[.1,.05,.1],atol=3e-6)
                    if key not in ('ASTEROID','DPT'):
                        if key=='Truth':pred=label(bank['z'])
                        elif key.startswith('Nearest'):
                            diff=(ref[None]-bank['y'][:,None,6])/[.2,.2,1,1]
                            d=(diff**2).sum(2)
                            if key=='NearestFull':d+=(((refq[None]-bank['q'][:,None])/[.1,.05,.1])**2).sum(2)
                            pred=lab[d.argmin(1)]
                        elif key in ('FMMode','GaussianMode'):pred=mode(z)
                        elif key=='FMMean':pred=label(z.mean(1))
                        else:pred=label(z[:,0])
                        np.testing.assert_array_equal(pred[valid],a[valid,1])
                    if key in ('FMOne','FMMean'):
                        with np.load(dst(s,'FMMode'+m[len(key):],sp)) as other:np.testing.assert_array_equal(other['samples'],z)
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
    pairs=['# E314 · Paired differences · all policies [mixed · includes heuristic], Truth and assignment diagnostics [ground-truth reference]',desc,'',
           '|Split|Contrast|Metric|Mean|95% interval|52 / 53 / 54|Mean Cost|Violation rate|','|---|---|---|---|---|---|---|---|']
    for j,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027280314+j).integers(128,size=(10000,128))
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
    def gap(a,b,t='OOD'):return entries[f'{t}/{a}-{b}/success_pp']
    g=gap('DPTMask','DPT')
    if g['mean']>=5 and gap('DPTMask','DPT','ID')['mean']>=0 and min(g['lo'],*g['seeds'])>0:
        verdict='supported · coordinate-removal effect for direct action'
    elif g['hi']<5:verdict='below threshold · coordinate removal for direct action under the practical size'
    else:verdict='on hold · coordinate-removal threshold for direct action not met'
    lines=['# E314 · Push Bar coordinate input and reaction-only training','',verdict,'',
         'In the initial run the first DPT save failed because the training-logging module was missing. [Technical record](E314/technical.md). The 60 existing original-policy results were preserved.',
         'The primary contrast is OOD DPTMask−DPT. [All episodes](E314/episodes.md) · [Paired differences](E314/contrasts.md)',
         'Per-attempt values are relative to those attempting; cumulative values are relative to all. After averaging fixed seeds, 128 pairs per split were paired-resampled 10,000 times.','',desc,'',
         'All policies [mixed · includes heuristic]; Truth and assignment diagnostics are [ground-truth reference].','',*table,'']
    for t in SPLITS:
        comparisons=[(m+'Mask',m) for m in src.METHODS[2:]]+[('Nearest','NearestFull'),('DPTMask','Nearest')]
        comparisons.extend(('FMModeMask',m+'Mask') for m in ('DPT','ASTEROID','Point','GaussianMode','FMMean'))
        for a,b in comparisons:
            v=gap(a,b,t)
            lines.append(f"- {t} {a}−{b} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    guard()
    lines+=['',*budget,'','Local W&B train/update and loss, eval ID·OOD/cumulative_success and cumulative_return.']
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E314',lines,verdict,paths(),lambda:jobs)
    log(verdict)
