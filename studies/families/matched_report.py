"""Paired seed/world checks, per-episode results and one local report per study."""
import sys,time,traceback,subprocess,fcntl
from matched_spec import *
from matched_fit import history
from length_finish import publish,pending
from shape_publish import package,report
from commit_report import metrics
from results import curves

def job(i,s,m,c,rows,kind):
    tag='Fit'+m if kind=='train' else m
    meta,_=package('E'+str(i),label(i),c['baseline'],tag,s,rows,environment=c['task'],eval_seed=c['eval_seed'],
        trials_per_split=128,K=c['K'],H=c['H'],retained_history=True,protocol_sha=c['protocol'],evaluation_protocol=PLAN.name,
        labels=c['labels'],batch_size=c['batch_size'],source_experiment='E'+str(BASE[i]),expert=c['expert'])
    meta['job_type']=kind
    meta['tags']+=c['tags']
    meta['name']=f'E{i} · {m} · s{s}'
    meta['config'].update(method=m,**{k:c[k] for k in ('updates','training_budget','comparison_suite','comparison_variable')})
    if m in c['reused']:meta['config'].update(updates=0,training_budget='reused frozen reference')
    elif i!=231:
        d=modeldir(i,s)
        proof=read(d/'history.json')
        meta['config'].update(collector=proof['collector'],assignment=read(d/(m+'.coverage'))['assignment'],
                              schedule='uniform' if m in REPLAY else 'stage',cache_sha=digest(d/'history.json'))
    return meta,rows

def entries(i,c,s,m,refs,data):
    rows=[dict(episode=j+1) for j in range(c['K'])]
    for sp in c['splits']:
        with np.load(raw(i,s,m,sp)) as f:d=dict(f)
        assert d['seed']==s and d['split']==sp and d['method']==m and d['protocol']==c['protocol'] and d['eval_seed']==c['eval_seed']
        assert d['reward'].shape==d['length'].shape==d['success'].shape==(128,c['K'])
        assert ((d['length']>0)&(d['length']<=c['H'])).all()
        for k,v in d.items():
            if v.dtype.kind in 'fc':assert np.isfinite(v).all()
            if k in ('world','source','keys','starts','pots','stones'):np.testing.assert_array_equal(refs.setdefault((sp,k),v),v)
        if m in c['reused'] or (i==231 and m=='FM'):
            for k,v in anchor(i,s,m,sp).items():
                if k not in ('protocol','seconds'):np.testing.assert_array_equal(d[k],v)
        if i==231:
            assert d['action'].shape==(128,10,20) and (d['length']==20).all()
            assert (d['submissions']<=3).all() and (d['potions']<=12).all()
            np.testing.assert_array_equal(d['reward'],d['step_reward'].sum(2))
            np.testing.assert_array_equal(d['success'],(d['step_reward']==15).any(2))
        elif i==227:np.testing.assert_array_equal(d['success'],d['reward']>0)
        else:np.testing.assert_array_equal(d['success'],d['progress']==(3 if i==230 else 2))
        data[sp,s,m]=metrics(d)
        for t,row in enumerate(rows):row[sp+'/episode']=t+1
        for k,v in curves(data[sp,s,m]).items():
            for t,y in enumerate(v):rows[t][sp+'/'+k]=float(y)
    jobs=[job(i,s,m,c,rows,'eval')]
    if i!=231 and m!='DPT':
        path=modeldir(i,s)
        fit=read(path/(m+'.json'))
        cov=read(path/(m+'.coverage'))
        proof=read(path/'history.json')
        assert cov['labels']==c['labels'] and cov['assignment']==proof['uniform' if m in REPLAY else 'assignment']
        assert fit['sha']==digest(path/(m+'.msgpack')) and fit['protocol']==c['protocol']
        assert all(r['train/updates']==4000*j//c['K'] and r['train/labels']==(c['labels'] if m in REPLAY else j*c['labels']//c['K'])
                   for j,r in enumerate(fit['rows'],1)) and len(fit['rows'])==c['K']
        jobs.append(job(i,s,m,c,fit['rows'],'train'))
    return jobs

def table(header):return ['|'+header+'|','|'+('---|'*(1+header.count('|')))]
def line(*a):return '|'+'|'.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in a)+'|'
def build(i):
    c=guard(i)
    folder=out(i)
    seeds=c['seeds']
    methods=c['methods']
    paths=[];jobs=[];data={};refs={}
    proof=[]
    for s in seeds:
        if i!=231:
            p=history(i,s)
            proof.append(f"- s{s} original collector weights match {p['exact']} · input and order record \`{digest(modeldir(i,s)/'history.json')}\`")
        for m in methods:
            jobs+=entries(i,c,s,m,refs,data)
            paths.extend(raw(i,s,m,sp) for sp in c['splits'])
    assert len(paths)==len(set(paths))==c['expected_split_files']
    res=table('Split|Method|Cumulative Return|Mean Cost|Episode violation rate|Episode success %|Discovered %')
    eps=table('Split|Method|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation rate|Episode success %|Discovered %')
    per=table('Split|Method|Seed|Cumulative Return|Mean Cost|Violation rate|Episode success %')
    diff=table('Split|Contrast|Δ cumulative Return|Task 95% interval|Per-seed Δ|Δ Cost|Δ violation rate')
    draws=np.random.default_rng(c['eval_seed']).integers(128,size=(4000,128))
    stats={}
    for sp in c['splits']:
        vals={}
        for m in methods:
            group=[data[sp,s,m] for s in seeds]
            v=curves({k:np.concatenate([d[k] for d in group]) for k in group[0]})
            vals[m]=np.stack([d['return'].sum(1) for d in group])
            for s,d in zip(seeds,group):
                per.append(line(sp,m,s,d['return'].sum(1).mean(),'—','—',d['success'].mean()))
            res.append(line(sp,m,vals[m].mean(),'—','—',v['mean_success'][-1],v['discovered'][-1]))
            for t in range(c['K']):
                eps.append(line(sp,m,t+1,v['return'][t],'—','—',v['cumulative_return'][t],'—','—','—',v['success'][t],v['discovered'][t]))
        primary=[]
        pairs=[]
        if i==231:primary=[('FM','Shift')]
        else:
            for suffix in ('Stage',''):
                vals['Dist'+suffix]=np.mean([vals[m+suffix] for m in METHODS[3:]],0)
                primary.append(('Dist'+suffix,'Point'+suffix))
                for m in METHODS[2:]:
                    old='Original'+m
                    vals[old]=np.stack([anchor(i,s,m,sp)['reward'].sum(1) for s in seeds])
                    pairs.append((m+suffix,old))
            pairs.extend((m,m+'Stage') for m in METHODS[2:])
        pairs+=list(product(methods,methods))
        for a,b in dict.fromkeys(primary+pairs):
            if a==b:continue
            delta=vals[a]-vals[b]
            lo,hi=np.quantile(delta.mean(0)[draws].mean(1),[.025,.975])
            by=delta.mean(1)
            stats[sp,a,b]=(delta.mean(),lo,hi,by.min())
            diff.append(line(sp,a+'−'+b,delta.mean(),f'[{lo:+.4f}, {hi:+.4f}]',', '.join(f'{v:+.4f}' for v in by),'—','—'))
    claims=[]
    main,other=('ID','OOD') if i==231 else ('OOD','ID')
    for a,b in primary:
        v,l,h,low=stats[main,a,b]
        margin=c['threshold']
        result='candidate for follow-up validation' if v>=margin and l>0 and low>0 and stats[other,a,b][0]>=-margin else 'expansion at this scale stopped' if h<margin else 'on hold'
        claims.append(f'{main} {a}−{b} {v:+.4f} [{l:+.4f}, {h:+.4f}] · criterion {margin} · {result}')
    verdict=' / '.join(claims)
    for name,lines in [('episodes',eps),('seeds',per),('contrasts',diff),('summary',res)]:
        (folder/(name+'.md')).write_text('\n'.join(lines)+'\n')
    notes=['# E'+str(i)+' · '+label(i),'',verdict,'',
        f"Seeds {seeds}, evaluation {c['eval_seed']}, 128 tasks per split, K{c['K']} H{c['H']}. History kept across episodes. Cost and budget are not defined and are shown as —.",
        '',c['expert'],'',
        'Original evaluation tasks reused. Intervals are 4,000 paired resamples per task after the seed mean and do not reflect training-seed variation or multiple comparisons. Expansion stopped is not an equivalence verdict.','']
    if i==231:
        notes+=['E209 models fixed. DPT·ASTEROID·Replay·Point·Gaussian·GMM4 reuse the original verification. FM reproduces all actions. The interventions below are diagnostics, not deployment policies.',
                '','[mixed · includes heuristic] [heuristic] Drop omits the z attention at inference. [heuristic] Zero replaces the z token with 0. [heuristic] Shift cyclically swaps in the z of another task at the same time point. [heuristic] UsePoint·UseGaussian·UseGMM4 read the same public history with that encoder and feed it to the FM controller. Each branch then rolls out independently, so path changes and input distribution shift are included.','']
    else:
        notes+=['DPT is based on the original fixed data. ASTEROID collects Student histories after the first-stage expert demonstration. Stage is cumulative replay, and the other four estimators and the direct-action Replay are the same full-permutation replay. Dist is the mean score of Gaussian·GMM4·FM. Original is each method trained on the original fixed data.',
                '',f"{c['labels']} action labels and 4,000×64 updates per method. The estimator is supervised with the additional context answer. All methods refer directly to the public history.",'',*proof,'']
        if i!=227:notes+=['[heuristic] When stratified label time points drawn at training coincide, the later time point is shifted by one step.','']
    notes += [f'[All episodes](E{i}/episodes.md) · [Per seed](E{i}/seeds.md) · [All paired differences](E{i}/contrasts.md)','',
        'In W&B, group by config.method and compare cumulative_return and success per split under job_type=eval.','']
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(f'E{i}',notes+res,verdict,paths,lambda:jobs)
    return jobs

def finish(i):
    from finalize import finalize
    jobs=build(i)
    text='Read only, no commands. Critique the conclusions and controls.\n'+PLAN.read_text()+'\n'+(out(i)/'draft.md').read_text()[:5000]
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=text,capture_output=True,text=True,timeout=90)
        (ROOT/f'checks/E{i}-review.err').write_text(r.stderr+('' if not r.returncode else r.stdout))
        if not r.returncode:(ROOT/f'checks/E{i}-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as exc:print(exc)
    for _ in range(8):
        if not any(pending(j) for j in jobs):break
        time.sleep(4)
    finalize(f'E{i}',f'E{i}')

def watch(stream):
    done=set()
    while True:
        batch=[];left=False
        for i in reversed(BASE):
            if not stream and (ROOT/f'reports/E{i}.md').exists():continue
            try:
                c=guard(i)
                for s,m in product(c['seeds'],c['methods']):
                    if (i,s,m) in done:continue
                    if not all(raw(i,s,m,sp).exists() for sp in c['splits']):
                        left=True
                        continue
                    if stream:
                        for j in entries(i,c,s,m,{},{}):
                            if pending(j):batch.append(j)
                        if any(pending(j) for j in batch):continue
                    done.add((i,s,m))
                if not stream and all((i,s,m) in done for s,m in product(c['seeds'],c['methods'])):finish(i)
            except Exception:
                left=True
                traceback.print_exc()
        if batch:
            try:publish(batch)
            except Exception:traceback.print_exc();time.sleep(30)
        elif not left:return
        else:time.sleep(10)
if __name__=='__main__':
    stream='--stream' in sys.argv
    with (ROOT/'logs'/('matched-stream.lock' if stream else 'matched-report.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch(stream)
