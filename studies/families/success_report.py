"""Publish verified paired comparisons and all episode curves via the local ledger."""
import fcntl
import subprocess
import time
import traceback
import numpy as np
from success_spec import *
from intervention_report import table,line,fmt
from commit_report import metrics
from results import curves
from shape_publish import package,report
from length_finish import publish,pending

def record(i,s,m,rows,typ):
    cfg=json.loads((out(i)/'manifest.json').read_text())
    t=typ=='train'
    key='Fit'+m if t else m
    meta,rows=package(f'E{i}',label(i),cfg['baseline'],key,s,rows,environment=cfg['task'],
        eval_seed=es(i),K=cfg['K'],H=cfg['H'],trials_per_split=cfg['trials_per_split'],
        retained_history=True,evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),
        labels=cfg['labels'],batch_size=64,source_experiment=f'E{source(i,m)}')
    meta.update(name=f'E{i} · {m} · s{s}',job_type=typ)
    meta['config'].update(method=m,comparison_suite=label(i),comparison_variable=cfg['comparison_variable'],
                          updates=4000 if t else 0,training_budget='4000 x 64' if t else 'frozen evaluation')
    meta['tags']+=cfg['tags']
    if m in refs(i):meta['tags'].append('reused-control')
    return meta,rows

def training(i,s,m):
    d=modeldir(i,s)
    def read(ext):return json.loads((d/(m+ext)).read_text())
    model=read('.json')
    assert model['sha']==digest(d/(m+'.msgpack')) and model['protocol']==digest(PLAN)
    rows=model['rows']
    assert rows[-1]['train/updates']==4000
    cov=read('.coverage')
    _,_,k,_,b,t,_=TASK[BASE[i]]
    assert cov['labels']==k*b*t
    if m not in METHODS[:2]:
        info=read('.order')
        assert info['unique']==k*b*t and len(info['source'])==k
        if i in DOSE:assert info['post_used']==4000*(48 if m=='Post75' else 16)
    return record(i,s,m,rows,'train'),cov

def evaluate(i,s,m,anchors):
    ref=source(i,m)
    _,n,k,h,*_=TASK[BASE[i]]
    rows=[dict(episode=a+1) for a in range(k)]
    values={}
    for sp in SPLITS:
        path=raw(ref,s,m,sp)
        if ref!=i:assert digest(path)==json.loads((out(ref)/'check.json').read_text())['sha256'][path.name]
        with np.load(path) as f:d=dict(f)
        assert d['eval_seed']==es(i) and d['seed']==s and d['method']==m and d['split']==sp
        if ref==i:assert d['protocol']==digest(PLAN)
        for name,v in d.items():
            if v.dtype.kind in 'fc':assert np.isfinite(v).all()
            if name in ('world','keys','starts','pots','stones','source','budget','common','stamp'):
                idx=(sp,name,s if name in ('common','stamp') else None)
                np.testing.assert_array_equal(anchors.setdefault(idx,v),v)
        for name in ('reward','success','length'):assert d[name].shape==(n,k)
        assert ((d['length']>0)&(d['length']<=h)).all()
        if i==209:
            assert 'cost' not in d and d['action'].shape==(n,k,h)
            np.testing.assert_array_equal(d['reward'],d['step_reward'].sum(-1))
            np.testing.assert_array_equal(d['success'],(d['step_reward']==15).any(-1))
        else:
            assert d['cost'].shape==(n,k) and d['budget'].shape==(n,) and (d['cost']>=0).all()
            np.testing.assert_array_equal(d['reward'],d['success'])
        if i in FORK:
            mask=d['common']
            with np.load(raw(BASE[i],s,'ASTEROID',sp)) as donor:
                np.testing.assert_array_equal(mask,donor['success'].cumsum(1)==donor['success'].astype(int))
                for u in ('reward','cost','length','success'):
                    np.testing.assert_array_equal(d[u][mask],donor[u][mask])
        data=metrics(d)
        values[sp]=data
        for u,seq in curves(data).items():
            for a,v in enumerate(seq):rows[a][sp+'/'+u]=float(v)
        for a,row in enumerate(rows):row[sp+'/episode']=a+1
    return record(i,s,m,rows,'eval'),values

def build(i):
    guard(i)
    e=BASE[i]
    task,n,k,h,b,t,margin=TASK[e]
    d=out(i)
    anchors={};jobs_out=[];paths=[];store={};counts=[]
    main='cumulative_return mean_cost cumulative_violation mean_success discovered'
    header='Cumulative Return|Mean Cost|Episode violation %|Episode success %|Success at least once %'
    top=table('Split|Method|'+header+'|Success after first success %')
    per=table('Split|Method|Seed|'+header+'|Tasks with follow-up episodes')
    ep=table('Split|Method|Episode|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Success at least once %')
    diff=table('Split|Contrast|Δ Cumulative Return|Δ Mean Cost|Δ Episode violation %p|Per-seed ΔR|Task 95% interval')
    fit=table('Method|Seed|Labels|Updates|New transitions|Parameters|Seconds|post exposure')
    for s in seeds(i):
        orders=[]
        if i not in FORK:
            for m in jobs(i):
                job,cov=training(i,s,m)
                jobs_out.append(job)
                last=job[1][-1]
                post='—'
                if m not in METHODS[:2]:
                    order=json.loads((modeldir(i,s)/(m+'.order')).read_text())
                    orders.append(order)
                    post=order['post_used']
                fit.append(line([m,s,cov['labels'],4000,last['train/fresh_steps'],cov['parameters'],round(last['train/seconds'],2),post]))
            assert all(a['source']==orders[0]['source'] for a in orders)
            if i not in DOSE:assert all(a['ordered']==orders[0]['ordered'] for a in orders)
            if i not in VALID:
                old=json.loads((modeldir(refs(i)['Replay'],s)/'Replay.order').read_text())
                assert orders[0]['source']==old['source']
                if i not in DOSE:assert orders[0]['ordered']==old['ordered']
    for m in names(i):
        group=[]
        for s in seeds(i):
            job,values=evaluate(i,s,m,anchors)
            jobs_out.append(job)
            group.append(values)
            for sp,a in values.items():
                paths.append(raw(source(i,m),s,m,sp))
                count=int(a['post_opportunities'].any(1).sum())
                counts.append(count)
                per.append(line([sp,m,s,*fmt(curves(a),main),count]))
        for sp in SPLITS:
            pack={u:np.concatenate([a[sp][u] for a in group]) for u in group[0][sp]}
            v=curves(pack)
            den=pack['post_opportunities'].sum()
            rate=f"{100*pack['post_successes'].sum()/den:.3f}" if den else '—'
            top.append(line([sp,m,*fmt(v,main),rate]))
            for a in range(k):
                ep.append(line([sp,m,a+1,*fmt(v,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success discovered',a)]))
            ret=pack['return'].reshape(len(group),n,k).sum(-1)
            def cost(q):return pack[q].reshape(len(group),n,k).mean(-1) if q in pack else np.zeros_like(ret)
            store[sp,m]=np.stack([ret,cost('cost'),cost('violation')])
    pairs=[primary(i)]
    bases=['DPT','ASTEROID']
    if i not in DOSE:
        bases+=['Point','Gaussian']
        for sp in SPLITS:store[sp,'Dist']=np.mean([store[sp,m] for m in METHODS[3:]],0)
        pairs+=[('Dist','Point'),('FM','GMM4')]
    if i not in FORK:bases+=['Replay']
    if i not in (*DOSE,*FORK):pairs+=[('Memory',m) for m in ('PlainMemory',*ABLATE)]
    pairs+=[(m,b0) for m in names(i) for b0 in bases if m!=b0]
    principal={};safe=True
    for sp in SPLITS:
        ix=np.random.default_rng(es(i)).integers(n,size=(4000,n))
        for a,ref in dict.fromkeys(pairs):
            base=store[sp,ref]
            y=store[sp,a]-base
            r,c,v=y.mean((1,2))
            sd=y[0].mean(1)
            lo,hi=np.quantile(y[0].mean(0)[ix].mean(1),[.025,.975])
            diff.append(line([sp,a+'−'+ref,f'{r:+.4f}',f'{c:+.4f}' if i!=209 else '—',f'{v:+.4f}' if i!=209 else '—',
                              ', '.join(f'{z:+.3f}' for z in sd),f'[{lo:+.4f}, {hi:+.4f}]']))
            if (a,ref)==primary(i):
                principal[sp]=(r,lo,hi,min(sd))
                safe &= c<=max(.01,base[1].mean()*.05) and v<=1
    split,other=('ID','OOD') if i==209 else ('OOD','ID')
    avg,lo,hi,minimum=principal[split]
    ok=avg>=margin and lo>0 and minimum>0 and principal[other][0]>=-margin and safe
    status='supported candidate' if ok else 'expansion stopped' if hi<margin or not safe else 'on hold'
    if i in FORK and min(counts)<30:status='on hold (too few branches)'
    verdict=f"{status} · {split} {'−'.join(primary(i))} {avg:+.4f} [{lo:+.4f}, {hi:+.4f}] · baseline {margin}"
    if i!=209:verdict+=' · relative safety limit '+('met' if safe else 'exceeded')
    detail=('Common ASTEROID trajectory up to the first successful episode, each policy from the next episode. Includes undiscovered tasks. Kept separate from ordinary free runs.' if i in FORK else
            'On the same Student visit history, queries with a previous success were repeatedly exposed at 75% or 25% of each batch. Replay is uniform.' if i in DOSE else
            'On identical Student data and uniform batches, direct Replay, the estimator and learned memory were compared. PlainMemory has no event loss, and NoSuccess·NoFailure remove one summary at evaluation. DPT uses fixed history, ASTEROID sequential collection. Only the estimator received ground-truth task supervision.')
    lines=[f'# E{i} · {label(i)}','',verdict,'',detail,'',
           f'Training seeds {seeds(i)}, evaluation {es(i)}, per split {n} tasks, K={k}, H={h}. Full history retained across episodes. '+('No Cost or budget. Success is submitting a +15 stone.' if i==209 else 'Original budget restored every episode.'),
           f'Existing controls {refs(i)}. The paired-task 95% interval uses 4,000 resamples and does not reflect training-seed variation or multiple comparisons.',
           f'[All episodes](E{i}/episodes.md) · [Per seed](E{i}/seeds.md) · [All contrasts](E{i}/contrasts.md) · [New training volume](E{i}/training.md). W&B config.method groups; eval cumulative_return, mean_cost, cumulative_violation per ID·OOD/episode and train/loss per train/updates.','']
    for name,arr in [('episodes',ep),('seeds',per),('contrasts',diff),('training',fit)]:
        (d/(name+'.md')).write_text('\n'.join(arr)+'\n')
    (d/'entries.json').write_text(json.dumps(jobs_out,allow_nan=False))
    assert len([v for v in paths if v.name.startswith(f'E{i}-')])==json.loads((d/'manifest.json').read_text())['expected_split_files']
    report(f'E{i}',lines+top,verdict,paths,lambda:jobs_out)
    return jobs_out

def review(i):
    content=[PLAN,out(i)/'draft.md',out(i)/'contrasts.md',REPO/'studies/families'/('success_fork.py' if i in FORK else 'success_train.py')]
    prompt='Review only, no commands. Critique protocol, confounds and result in English, 150 words.\n'
    prompt+='\n'.join(f.read_text().split('[Local W&B]')[0][:12000] for f in content)
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=prompt,capture_output=True,text=True,timeout=90)
        (ROOT/f'checks/E{i}-review.err').write_text(r.stderr+('' if not r.returncode else r.stdout))
        if not r.returncode:(ROOT/f'checks/E{i}-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as err:note('review unavailable',i,err)

def watch():
    from finalize import finalize
    seen=set()
    anchors={i:{} for i in BASE}
    while True:
        live=False
        batch=[]
        for i in BASE:
            if (ROOT/f'reports/E{i}.md').exists():continue
            live=True
            try:
                guard(i)
                for m in names(i):
                    for s in seeds(i):
                        if (i,m,s) in seen:continue
                        if not all(raw(source(i,m),s,m,sp).exists() for sp in SPLITS):continue
                        ev,_=evaluate(i,s,m,anchors[i])
                        bundle=[ev]
                        if m in jobs(i) and i not in FORK:bundle.append(training(i,s,m)[0])
                        batch.extend(v for v in bundle if pending(v))
                        seen.add((i,m,s))
                        note('checked',i,m,s)
                if all((i,m,s) in seen for s in seeds(i) for m in names(i)):
                    records=build(i)
                    review(i)
                    try:publish([v for v in records if pending(v)])
                    except Exception:traceback.print_exc()
                    finalize(f'E{i}',f'E{i}')
            except Exception:traceback.print_exc()
        if not live:return
        try:publish([v for v in batch if pending(v)])
        except Exception:traceback.print_exc()
        time.sleep(15)

if __name__=='__main__':
    with (ROOT/'logs/success-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()
