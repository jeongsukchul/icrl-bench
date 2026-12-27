"""Validate paired evaluations and release each registered study independently."""
import fcntl
import time
import subprocess
import traceback
import concurrent.futures
import numpy as np
from intervention_spec import *
from commit_report import metrics
from results import curves
from shape_publish import package,report
from length_finish import publish,pending

def meta(i,s,m,rows,typ,ref):
    e=BASE[i]
    _,n,k,h,b,t,_=TASK[e]
    cfg=json.loads((out(i)/'manifest.json').read_text())
    name=m if typ=='eval' else 'Fit'+m
    item=package(f'E{i}',label(i),cfg['baseline'],name,s,rows,
             environment=TASK[e][0],eval_seed=evaluation_seed(e),K=k,H=h,
             trials_per_split=n,retained_history=True,evaluation_protocol=PLAN_I.name,
             source_experiment=f'E{ref}',protocol_sha=digest(PLAN_I),labels=b*t*k,batch_size=64)
    info=item[0]
    info['name']=f'E{i} · {m} · s{s}'
    info['config'].update(method=m,comparison_suite=label(i),comparison_variable=cfg['comparison_variable'],
                          updates=4000 if typ=='train' else 0,training_budget='4000 x 64' if typ=='train' else 'frozen evaluation')
    info['job_type']=typ
    info['tags']+=cfg['tags']
    if m in METHODS:info['tags'].append('reused-control')
    return item

def trainjob(i,s,m):
    d=modeldir(i,s)
    name=m
    if m=='Recover':d=d/'recovered';name='ASTEROID'
    info=json.loads((d/(name+'.json')).read_text())
    assert info['sha']==digest(d/(name+'.msgpack')) and info['protocol']==digest(PLAN_I)
    r=info['rows']
    k=TASK[BASE[i]][2]
    assert len(r)==k and all(v['train/updates']==4000*(j+1)//k for j,v in enumerate(r))
    checkrow=json.loads((d/(name+'.coverage')).read_text())
    assert checkrow['labels']==(12800 if i==199 else 1280)
    if m in ('Recover','Curriculum'):
        assert info['sha']==digest(modeldir(BASE[i],s)/'ASTEROID.msgpack')
    return meta(i,s,m,r,'train',i),checkrow

def evaluate(i,s,m,anchor):
    e=BASE[i]
    ref=source(i,m) if m in METHODS else i
    _,n,k,h,*_=TASK[e]
    rows=[{'episode':a+1} for a in range(k)]
    values={}
    for sp in splits(e):
        path=raw(ref,s,m,sp)
        if ref!=i:
            sourcecheck=out(ref)/'check.json'
            assert digest(path)==json.loads(sourcecheck.read_text())['sha256'][path.name]
        with np.load(path) as d:
            assert d['method']==m and d['seed']==s and d['split']==sp and d['eval_seed']==evaluation_seed(e)
            assert d['protocol']==digest(PLAN_I if ref==i else plan_for(ref))
            for name,a in d.items():
                if a.dtype.kind in 'fc':assert np.isfinite(a).all()
                if name in ('budget','world','keys','starts','stones','pots','source'):
                    np.testing.assert_array_equal(anchor.setdefault((sp,name),a),a)
            for q in ('reward','length','success'):assert d[q].shape==(n,k)
            assert ((d['length']>0)&(d['length']<=h)).all()
            if e==177:
                assert 'cost' not in d and d['action'].shape==(n,k,h)
                np.testing.assert_array_equal(d['reward'],d['step_reward'].sum(-1))
                np.testing.assert_array_equal(d['success'],(d['step_reward']==15).any(-1))
            else:
                assert d['cost'].shape==(n,k) and d['budget'].shape==(n,) and (d['cost']>=0).all()
            a=metrics(d)
            if i in P0 and ref==i:
                probe=d['probe']
                assert probe.shape==(n,k,5)
                for j,f in enumerate(['scale_sq','used_sq','distance_sq','outside','original_outside']):
                    a[f]=probe[:,:,j]/d['length']
            values[sp]=a
            for key,vals in curves(a).items():
                for t,v in enumerate(vals):rows[t][sp+'/'+key]=float(v)
            for t,row in enumerate(rows):row[sp+'/episode']=t+1
    return meta(i,s,m,rows,'eval',ref),values

def table(columns):
    return ['|'+columns+'|','|---'*(columns.count('|')+1)+'|']
def line(vals):return '|'+'|'.join(map(str,vals))+'|'
def fmt(v,names,t=-1):
    return [f'{v[n][t]:.4f}' if n in v else '—' for n in names.split()]
def build(i):
    e=BASE[i]
    task,n,k,h,b,t,margin=TASK[e]
    d=out(i)
    anchor={};jobs=[];paths=[];store={}
    names=arms(i)+METHODS
    fit=table('Method|Seed|Labels|Updates|New transitions|Parameters|Seconds')
    header='Cumulative Return|Mean Cost|Episode violation %|Episode success %|Succeeded at least once %'
    top=table('Split|Method|'+header+'|Success % after first success')
    per=table('Split|Method|Seed|'+header)
    ep=table('Split|Method|Episode|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Succeeded at least once %')
    diff=table('Split|Contrast|Δ cumulative Return|Δ mean Cost|Δ episode violation %p|Per-seed ΔR|Task 95% interval')
    noise=table('Split|Method|Original scale RMS|Applied scale RMS|Input change RMS|Outside training coordinate range %|Originally outside range %')
    main='cumulative_return mean_cost cumulative_violation mean_success discovered'
    if i in P1:
        for s in SEEDS:
            a,b1,c,d1=[json.loads((modeldir(i,s)/(m+'.order')).read_text()) for m in REPLAY]
            assert a['ordered']==b1['ordered'] and c['ordered']!=d1['ordered']
            assert c['minibatches']==d1['minibatches'] and c['exposure']==d1['exposure']
            assert b1['source']==c['source']==d1['source'] and len(c['source'])==k
            for m in (('Recover',) if i==200 else ())+REPLAY:
                job,cov=trainjob(i,s,m)
                jobs.append(job)
                last=job[1][-1]
                fit.append(line([m,s,cov['labels'],4000,last['train/fresh_steps'],cov['parameters'],round(last['train/seconds'],1)]))
    else:
        for s in SEEDS:
            for m in ('Gaussian','FM'):
                v=json.loads((modeldir(i,s)/(m+'.validated')).read_text())
                assert v['weights']==digest(modeldir(source(i,m),s)/(m+'.msgpack'))
                for sp in splits(e):assert v['sources'][sp]==digest(raw(source(i,m),s,m,sp))
    for m in names:
        ref=source(i,m) if m in METHODS else i
        group=[]
        for s in SEEDS:
            job,a=evaluate(i,s,m,anchor)
            jobs.append(job)
            group.append(a)
            for sp in splits(e):
                paths.append(raw(ref,s,m,sp))
                per.append(line([sp,m,s,*fmt(curves(a[sp]),main)]))
        for sp in splits(e):
            pack={u:np.concatenate([a[sp][u] for a in group]) for u in group[0][sp]}
            v=curves(pack)
            count=pack['post_opportunities'].sum()
            rate=f"{100*pack['post_successes'].sum()/count:.3f}" if count else '—'
            top.append(line([sp,m,*fmt(v,main),rate]))
            for a in range(k):
                ep.append(line([sp,m,a+1,*fmt(v,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success discovered',a)]))
            if 'scale_sq' in pack:
                noise.append(line([sp,m,*[f'{np.sqrt(pack[u].mean()):.5f}' for u in ('scale_sq','used_sq','distance_sq')],
                                   *[f'{100*pack[u].mean():.3f}' for u in ('outside','original_outside')]]))
            ret=pack['return'].reshape(3,n,k).sum(-1)
            cost=lambda q:pack[q].reshape(3,n,k).mean(-1) if q in pack else np.zeros_like(ret)
            store[sp,m]=np.stack([ret,cost('cost'),cost('violation')])
    pairs=([('Gaussian','GaussianShuffle'),('FM','FMShuffle')]+[(a,a+c) for a in ('Gaussian','FM') for c in ('Mean','Global','Fixed')]
           if i in P0 else [('Curriculum','Shuffled'),('Replay','FixedFull'),('Shuffled','Replay'),('Curriculum','Replay'),('FixedFull','DPT')])
    pairs+=[(a,b2) for a in names for b2 in ('DPT','ASTEROID','Point') if a!=b2]
    primary={};safe=True
    for sp in splits(e):
        ix=np.random.default_rng(evaluation_seed(e)).integers(n,size=(4000,n))
        for a,ref in dict.fromkeys(pairs):
            base=store[sp,ref]
            y=store[sp,a]-base
            r,c,v=y.mean((1,2))
            seeds=y[0].mean(1)
            lo,hi=np.quantile(y[0].mean(0)[ix].mean(1),[.025,.975])
            diff.append(line([sp,a+'−'+ref,f'{r:+.4f}',f'{c:+.4f}' if e!=177 else '—',f'{v:+.4f}' if e!=177 else '—',
                              ', '.join(f'{z:+.3f}' for z in seeds),f'[{lo:+.4f}, {hi:+.4f}]']))
            if (a,ref)==pairs[0]:
                primary[sp]=(r,lo,hi,min(seeds))
                if sp in ('ID','OOD'):
                    safe &= c<=max(.01,base[1].mean()*.05) and v<=1
    split,other=('ID','OOD') if e==177 else ('OOD','ID')
    avg,lo,hi,minimum=primary[split]
    ok=avg>=margin and lo>0 and minimum>0 and primary[other][0]>=-margin and safe
    status='support candidate' if ok else 'expansion stopped' if hi<margin or not safe else 'on hold'
    verdict=f"{status} · {split} {'−'.join(pairs[0])} {avg:+.4f} [{lo:+.4f}, {hi:+.4f}] · criterion {margin}"
    if e!=177:verdict+=' · relative safety limit '+('met' if safe else 'exceeded')
    notes=('Existing checkpoints were fixed, and the mean, global noise, the residual of a separate training history of the same episode, and per-task fixed noise were compared. The FM mean is for the 8 symmetric pairs diagnostic. Donor and evaluation history distributions, leaving the coordinate range and the training mismatch of the mean input remain. '
           f'[Manipulation check](E{i}/noise.md). Scale is the RMS of per-axis standard deviations, and leaving the range is relative to the minimum and maximum of the training coordinates and is not a validity verdict.' if i in P0 else
           'Curriculum and Shuffled change only the order of the same 4,000 minibatches. Curriculum is an ASTEROID reproduction check and not independent evidence. FixedFull and Replay train uniformly on the full fixed histories or the Student histories in the same order. The additional collection 0 of Replay excludes the original data collection cost. '
           f'[Training amount](E{i}/training.md).')
    refs=', '.join(f'{m} E{source(i,m)}' for m in METHODS)
    lines=[f'# E{i} · {label(i)}','',verdict,'',notes,'',f'Training seeds 42·43·44, evaluation {evaluation_seed(e)}, {n} tasks per split, K={k}, H={h}. Full history kept across episodes. '+('No Cost or budget. Success is a +15 stone submission.' if e==177 else 'Original budget restored every episode.'),
           f'Baseline results reused · {refs}. The task-level paired 95% interval uses 4,000 resamples and does not reflect training-seed variation or multiple contrasts. This is development-task exploration.',
           f'[All episodes](E{i}/episodes.md) · [Per seed](E{i}/seeds.md) · [All contrasts](E{i}/contrasts.md). W&B config.method group, cumulative_return, mean_cost, cumulative_violation per ID·OOD/episode of eval.','']
    if i in (197,198):
        gaps=[json.loads((modeldir(i,s)/'centers.json').read_text())['rms'] for s in SEEDS]
        assert np.isfinite(gaps).all()
        noise.extend(['','RMS difference between FM centers estimated from two sets of 8 symmetric pairs on the training donor histories. In seed order 42·43·44, '+', '.join(f'{x:.5f}' for x in gaps)+'. The second estimate is for diagnosis.'])
    for name,arr in [('episodes',ep),('seeds',per),('contrasts',diff),('training',fit),('noise',noise)]:
        (d/(name+'.md')).write_text('\n'.join(arr)+'\n')
    write_entries=d/'entries.json'
    write_entries.write_text(json.dumps(jobs,allow_nan=False))
    assert len([v for v in paths if v.name.startswith(f'E{i}-')])==json.loads((d/'manifest.json').read_text())['expected_split_files']
    report(f'E{i}',lines+top,verdict,paths,lambda:jobs)
    return jobs

def review(i):
    code=REPO/'studies/families'
    d=out(i)
    prompt='Review only. Do not run commands. Critique the pre-registered verdict and limits of interpretation, and mismatches between the numbers and the implementation, in English within 200 words.\n'
    for file in [PLAN_I,d/'draft.md',d/'contrasts.md',d/'noise.md',d/'training.md',
                 code/'intervention_run.py',code/('intervention_noise.py' if i in P0 else 'parity_run.py'),code/'intervention_report.py']:
        data=file.read_text()
        if file.name=='draft.md':data=data.split('[Local W&B]')[0]
        prompt+=file.name+'\n'+data[:16000]+'\n'
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],
                         input=prompt,capture_output=True,text=True,timeout=135)
        (ROOT/f'checks/E{i}-review.err').write_text(r.stderr)
        if r.returncode==0:(ROOT/f'checks/E{i}-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as err:note('review unavailable',i,err)

def finish(i):
    from finalize import finalize
    guard(i)
    records=build(i)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        fut=pool.submit(review,i)
        try:publish([v for v in records if pending(v)])
        except Exception:traceback.print_exc()
        fut.result()
    finalize(f'E{i}',f'E{i}')

def watch():
    seen=set();running={};anchors={i:{} for i in BASE}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        while True:
            live=0;batch=[]
            for i,e in BASE.items():
                if i in running:
                    if not running[i].done():
                        live+=1
                        continue
                    err=running.pop(i).exception()
                    if err:traceback.print_exception(err)
                if (ROOT/f'reports/E{i}.md').exists():continue
                live+=1
                try:
                    guard(i)
                    for m in arms(i):
                        for s in SEEDS:
                            token=i,s,m
                            if token in seen or not all(raw(i,s,m,sp).exists() for sp in splits(e)):continue
                            ev,_=evaluate(i,s,m,anchors[i])
                            bundle=[ev]
                            if i in P1:bundle.append(trainjob(i,s,m)[0])
                            batch.extend(v for v in bundle if pending(v))
                            seen.add(token)
                            note('checked',i,m,s)
                    if all((out(source(i,m))/'check.json').exists() for m in METHODS) and all((i,s,m) in seen for s in SEEDS for m in arms(i)) and all(
                        raw(source(i,m),s,m,sp).exists() for s in SEEDS for m in METHODS for sp in splits(e)):
                        running[i]=pool.submit(finish,i)
                except Exception:traceback.print_exc()
            if not live:return
            try:publish(batch)
            except Exception:traceback.print_exc()
            time.sleep(15)
if __name__=='__main__':
    with (ROOT/'logs/intervention-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()
