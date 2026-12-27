"""Verify matched labels and paired worlds, compute predeclared contrasts, publish once."""
import fcntl,sys,time,subprocess,traceback,concurrent.futures
import numpy as np
from length_finish import pending,publish
from commit_report import metrics
from results import curves
from shape_publish import package,report
from parity_spec import *

def job(i,s,m,rows,kind,**extra):
    task,n,k,h,b,t,_=TASK[i]
    meta,_=package(f'E{i}',task+' matched labels','DPT',('Fit' if kind=='train' else '')+m,s,rows,
        environment=task,eval_seed=evaluation_seed(i),K=k,H=h,trials_per_split=n,retained_history=True,
        protocol_sha=digest(plan_for(i)),evaluation_protocol=plan_for(i).name,labels=b*t*k,batch_size=64,**extra)
    meta['config'].update(method=m,comparison_suite=f'Parity-E{i}',updates=4000,training_budget='4000 x 64')
    meta['job_type']=kind
    meta['tags']+=['paired-eval','matched-labels',task]
    if i==195:
        meta['config'].update(baseline='Point',comparison_suite='Alchemy-E195',comparison_variable='estimator',
            source='E177 ASTEROID',assignment=json.loads((out(i)/'manifest.json').read_text())['cache'][str(s)]['assignment'])
        meta['tags'].append('asteroid-replay')
    if i==210:
        from lake_replay import source
        evidence=source(s)
        meta['config'].update(baseline='Point',comparison_suite='LakeReplay-E210',comparison_variable='estimator',
            source='E190 ASTEROID',assignment=evidence['assignment'],collector=evidence['checkpoint'])
        meta['name']=f'E210 · {m} · s{s}'
        meta['tags'].append('asteroid-replay')
    return meta,rows

def training(i,m,s):
    d=modeldir(i,s)
    path=d/(m+'.json')
    if not path.exists():return
    cfg=json.loads(path.read_text())
    assert cfg['protocol']==digest(plan_for(i)) and cfg['sha']==digest(d/(m+'.msgpack'))
    r=cfg['rows']
    _,_,k,_,b,t,_=TASK[i]
    assert len(r)==k and all(x['train/updates']==4000*a//k and x['train/labels']==a*b*t for a,x in enumerate(r,1))
    return job(i,s,m,r,'train')

def validate(i,m,s,refs):
    _,n,k,h,*_=TASK[i]
    rows=[{'episode':t+1} for t in range(k)]
    res={}
    for sp in splits(i):
        with np.load(raw(i,s,m,sp)) as f:
            assert f['seed']==s and f['method']==m and f['split']==sp and f['eval_seed']==evaluation_seed(i)
            assert f['protocol']==digest(plan_for(i))
            assert f['reward'].shape==f['success'].shape==f['length'].shape==(n,k)
            assert ((f['length']>0)&(f['length']<=h)).all()
            for a in f.files:
                x=f[a]
                if x.dtype.kind in 'fc':assert np.isfinite(x).all()
                if a in ('world','starts','keys','slip','budget','source','stones','pots'):
                    np.testing.assert_array_equal(refs.setdefault((sp,a),x),x)
            if i in (177,195):
                assert f['action'].shape==(n,k,h) and (f['length']==h).all()
                np.testing.assert_array_equal(f['reward'],f['step_reward'].sum(-1))
                np.testing.assert_array_equal(f['success'],(f['step_reward']==15).any(-1))
                assert (f['submissions']<=3).all() and (f['potions']<=12).all()
            if i in REACH:np.testing.assert_array_equal(f['success'],f['progress']==REACH[i])
            if i in (178,179,189):assert f['cost'].shape==(n,k) and f['budget'].shape==(n,)
            res[sp]=a=metrics(f)
            for name in ['submissions','potions','progress']:
                if name in f:a[name]=f[name]
            for t in range(k):rows[t][sp+'/episode']=t+1
            for name,vals in curves(a).items():
                for t,v in enumerate(vals):rows[t][sp+'/'+name]=float(v)
    return job(i,s,m,rows,'eval'),res

def build(i):
    check(i)
    task,n,k,h,b,t,margin=TASK[i]
    folder=out(i)
    anchors={};jobs=[];paths=[];store={};sign={}
    def table(labels):return ['|'+labels+'|','|---'*(1+labels.count('|'))+'|']
    training_table=table('Method|Seed|Action labels|Wait labels|History transition pool|Parameters|Training seconds')
    header='Cumulative Return|Mean Cost|Episode violation %|Episode success %|Succeeded at least once %'
    top=table('Split|Method|'+header)
    per=table('Split|Method|Seed|'+header)
    ep=table('Split|Method|Episode|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Succeeded at least once %|Mean submissions|Mean potions|Mean progress count')
    diff=table('Split|Comparison|Δ cumulative Return|Δ mean Cost|Δ violation %p|Per-seed ΔR|Task 95% interval')
    def fmt(v,keys,t=-1):return '|'.join(f'{v[a][t]:.4f}' if a in v else '—' for a in keys.split())
    main='cumulative_return mean_cost cumulative_violation mean_success discovered'
    def add(sp,m,allrows):
        d={q:np.concatenate([a[q] for a in allrows]) for q in allrows[0]}
        v=curves(d)
        top.append(f'|{sp}|{m}|'+fmt(v,main)+'|')
        for z in range(k):
            ep.append(f'|{sp}|{m}|{z+1}|'+fmt(v,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success discovered submissions potions progress',z)+'|')
        r=d['return'].reshape(-1,n,k)
        cost=lambda q:d.get(q,np.zeros_like(d['return'])).reshape(-1,n,k).mean(-1)
        store[sp,m]=np.stack([r.sum(-1),cost('cost'),cost('violation')])
    for m in methods(i):
        group=[]
        for s in SEEDS:
            jobtrain=training(i,m,s)
            jobs.append(jobtrain)
            a=json.loads((modeldir(i,s)/(m+'.coverage')).read_text())
            assert a['assignment']==sign.setdefault(s,a['assignment']) and a['labels']==b*t*k
            if i==195:
                reference=json.loads((folder/'manifest.json').read_text())['cache'][str(s)]
                assert all(a[field]==reference[field] for field in ('labels','noops','assignment'))
                a['available']=reference['steps']
            if i==210:
                from lake_replay import source
                ref=source(s)
                assert a['assignment']==ref['assignment'] and a['available']==0
                a['available']=ref['available']
            wait=a['noops'] if i in (177,195) else '—'
            training_table.append(f"|{m}|{s}|{a['labels']}|{wait}|{a['available']}|{a['parameters']}|{jobtrain[1][-1]['train/seconds']:.1f}|")
            entry,arr=validate(i,m,s,anchors)
            group.append(arr);jobs.append(entry)
            for sp in splits(i):
                paths.append(raw(i,s,m,sp))
                per.append(f'|{sp}|{m}|{s}|'+fmt(curves(arr[sp]),main)+'|')
        for sp in splits(i):add(sp,m,[z[sp] for z in group])
    reproduced=True
    if i==195:
        from replay195_report import references,contrasts,explain
        reproduced=references(anchors,add,per,fmt,main)
    if i==210:
        from lake_report import references,contrasts,explain
        reproduced=references(anchors,add,per,fmt,main)
    if i in REACH or i==193:
        for sp in splits(i):
            with np.load(folder/f'expert-{sp}.npz') as f:
                for key in ('world','starts'):
                    if key in f:np.testing.assert_array_equal(f[key],anchors[sp,key])
                a=metrics(dict(f,length=np.full((n,k),h)))
                if 'progress' in f:a['progress']=f['progress']
                add(sp,'Expert',[a])
    primary={};safe=True
    for sp in splits(i):
        val=lambda m:store[sp,m]
        rng=np.random.default_rng(evaluation_seed(i))
        ix=rng.integers(n,size=(4000,n))
        def compare(label,x):
            avg,c,v=x.mean((1,2))
            sd=x[0].mean(-1)
            lo,hi=np.quantile(x[0].mean(0)[ix].mean(1),[.025,.975])
            costs=f'{c:+.4f}|{v:+.4f}' if i in (178,179,189) else '—|—'
            diff.append(f'|{sp}|{label}|{avg:+.4f}|{costs}|'+', '.join(f'{u:+.3f}' for u in sd)+f'|[{lo:+.4f}, {hi:+.4f}]|')
            return avg,lo,hi,min(sd)
        change=np.mean([val(m) for m in ('Gaussian','GMM4','FM')],0)-val('Point')
        primary[sp]=compare('distribution mean−Point',change)
        if sp in ('ID','OOD'):
            safe &= change[1].mean()<=max(.05*val('Point')[1].mean(),.01) and change[2].mean()<=1
        if i in (195,210):contrasts(compare,val,change)
        for ref in ['DPT','ASTEROID']:
            for m in methods(i):
                if ref!=m:compare(m+'−'+ref,val(m)-val(ref))
        for m in ['Gaussian','GMM4']:compare('FM−'+m,val('FM')-val(m))
    a,bother=('ID','OOD') if i in (177,195) else ('OOD','ID')
    avg,lo,hi,small=primary[a]
    good=safe and small>0 and avg>=margin and lo>0 and primary[bother][0]>=-margin
    status='supported candidate' if good else 'expansion stopped' if hi<margin or not safe else 'on hold'
    if not reproduced:status='on hold (FM reproduction mismatch)'
    verdict=f'{status} · {a} distribution mean−Point {avg:+.4f} [{lo:+.4f}, {hi:+.4f}] · criterion {margin}'
    if i in (178,179,189):verdict+=' · safety limit '+('met' if safe else 'exceeded')
    details={177:'Official rotation·perception mapping·graph randomization. OOD is the condition that changes graph frequencies by fixing bottleneck3. Success is submitting at least one +15 stone in the episode. DPTAux only adds a ground-truth auxiliary loss, and FMReplay reuses the ASTEROID visitation history.',
        179:'A controlled task that reveals the coordinates of the 8 hazard zones and the absolute value of the goal coordinates.',
        189:'Gain shifts only the actuation gain, Start only the start width, and OOD both.',
        190:'Slip changes only the move invalidation, Map only the map, and OOD both.',
        191:'Rule-type pairs were split with respect to the Student. The existing Teacher may have been exposed beforehand. Three means three rules.'}
    if i in (195,210):details[i]=explain()
    seeds={178:'E59',179:'E59',189:'E78',190:'E72',210:'E72',192:'E57',193:'E61'}
    lines=[f'# E{i} · {task} · action-label control','',verdict,'',details.get(i,''),
       f'Training 42·43·44, evaluation {evaluation_seed(i)}, {n} tasks per split, K={k}, H={h}. History kept. '+('Budget restored every episode.' if i in (178,179,189) else 'No Cost·budget.'),
       ('Evaluation task bank source '+seeds[i] if i in seeds else f'Goal·start generation 2026124180, N={REACH[i]} and per split.' if i in REACH else ''),
       f'{k*b*t} action labels, 4,000 updates, batch 64. The ASTEROID style collects the visitation history. Latent-variable models receive additional supervision from the ground-truth task. '+('The four methods of E195 reuse the same history with no extra collection, and their parameter counts differ. The collection amount differs per E177 reference group.' if i==195 else 'Model size and interaction amount differ.'),
       'The 95% intervals are 4,000 resamples of paired tasks and do not reflect training-seed variation or multiple comparisons. Exploratory results.',
       f'[All episodes](E{i}/episodes.md) · [per seed](E{i}/seeds.md) · [training amount](E{i}/training.md) · [all contrasts](E{i}/contrasts.md). In W&B, group by config.method and compare cumulative_return, mean_cost, cumulative_violation per ID·OOD/episode of eval, and train/loss per train/updates.','']
    for name,table_rows in [('training',training_table),('episodes',ep),('seeds',per),('contrasts',diff)]:
        (folder/(name+'.md')).write_text('\n'.join(table_rows)+'\n')
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    assert len(paths)==json.loads((folder/'manifest.json').read_text())['expected_split_files']
    if i==210:
        lines[0]='# E210 · MetaFrozenLake · shared ASTEROID visitation history'
        paths.extend(raw(190,s,m,sp) for s in SEEDS for m in METHODS for sp in splits(190))
        assert len(paths)==120
    report(f'E{i}',lines+top,verdict,paths,lambda:jobs)

def review(i):
    d=out(i)
    code=REPO/'studies/families'
    text='Review only. Do not run commands. Review the pre-registered verdict and limitations from the design, verification code and numbers. In English, at most 200 words.\n'
    for f in [plan_for(i),d/'draft.md',d/'training.md',d/'contrasts.md',code/'parity_run.py',code/'parity_finish.py',code/('official_env.py' if i in (177,195) else 'parity_world.py')]:
        text+=f.read_text().split('[Local W&B]')[0][:14000]+'\n'
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=text,capture_output=True,text=True,timeout=125)
        (ROOT/f'checks/E{i}-review.err').write_text(r.stderr)
        if r.returncode==0:(ROOT/f'checks/E{i}-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as err:note('review unavailable',err)

def finish(i):
    from finalize import finalize
    build(i)
    entries=json.loads((out(i)/'entries.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        fut=pool.submit(review,i)
        try:publish([x for x in entries if pending(x)])
        except Exception:traceback.print_exc()
        fut.result()
    finalize(f'E{i}',f'E{i}')

def watch(studies=None):
    if studies is None:studies=[i for i in TASK if i not in (195,210)]
    refs={};seen=set();active={}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        while True:
            batch=[]
            for i in studies:
                if i in active:
                    if not active[i].done():continue
                    if active[i].exception():traceback.print_exception(active[i].exception())
                    del active[i]
                if (ROOT/f'reports/E{i}.md').exists():continue
                check(i)
                try:
                    for s in SEEDS:
                        for m in methods(i):
                            if (i,s,m) in seen or not all(raw(i,s,m,sp).exists() for sp in splits(i)):continue
                            train=training(i,m,s)
                            ev=validate(i,m,s,refs.setdefault(i,{}))[0]
                            batch.extend(x for x in (train,ev) if pending(x))
                            seen.add((i,s,m))
                    if all((i,s,m) in seen for s in SEEDS for m in methods(i)):
                        active[i]=pool.submit(finish,i)
                except Exception:traceback.print_exc()
            if all((ROOT/f'reports/E{i}.md').exists() for i in studies):break
            try:publish(batch)
            except Exception:traceback.print_exc()
            time.sleep(15)

if __name__=='__main__':
    with (ROOT/'logs/parity-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()
