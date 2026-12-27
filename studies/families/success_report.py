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
    header='누적 Return|평균 Cost|회차 위반 %|회차 성공 %|한 번 이상 성공 %'
    top=table('분할|방법|'+header+'|최초 성공 후 성공 %')
    per=table('분할|방법|시드|'+header+'|후속 회차 있는 과제 수')
    ep=table('분할|방법|회차|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|성공 %|한 번 이상 성공 %')
    diff=table('분할|대조|Δ 누적 Return|Δ 평균 Cost|Δ 회차 위반 %p|시드별 ΔR|과제 95% 구간')
    fit=table('방법|시드|라벨|업데이트|신규 전이|파라미터|초|post 노출')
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
    status='지지 후보' if ok else '확대 중단' if hi<margin or not safe else '보류'
    if i in FORK and min(counts)<30:status='보류 (분기 수 부족)'
    verdict=f"{status} · {split} {'−'.join(primary(i))} {avg:+.4f} [{lo:+.4f}, {hi:+.4f}] · 기준 {margin}"
    if i!=209:verdict+=' · 상대 안전 한도 '+('충족' if safe else '초과')
    detail=('첫 성공 회차까지 ASTEROID 공통 궤적, 다음 회차부터 각 정책. 미발견 과제 포함. 일반 자유 주행과 분리한다.' if i in FORK else
            '같은 Student 방문 이력에서 이전 성공이 있는 질의를 각 배치 75% 또는 25%로 반복 노출했다. Replay는 균일하다.' if i in DOSE else
            '동일 Student 데이터와 균일 배치에서 직접 Replay, 추정기, 학습 기억을 비교했다. PlainMemory는 사건 손실이 없고 NoSuccess·NoFailure는 평가 때 요약 하나를 제거한다. DPT는 고정 이력, ASTEROID는 순차 수집이다. 추정기만 정답 과제 감독을 받았다.')
    lines=[f'# E{i} · {label(i)}','',verdict,'',detail,'',
           f'학습 시드 {seeds(i)}, 평가 {es(i)}, 분할당 {n}과제, K={k}, H={h}. 회차 간 전체 이력 유지. '+('Cost·예산 없음. 성공은 +15 돌 제출.' if i==209 else '회차마다 원 예산 복원.'),
           f'기존 대조군 {refs(i)}. 대응 과제 95% 구간은 4천 회 재표집이며 학습 시드 변동과 다중 비교를 반영하지 않는다.',
           f'[전 회차](E{i}/episodes.md) · [시드별](E{i}/seeds.md) · [전체 대조](E{i}/contrasts.md) · [신규 학습량](E{i}/training.md). W&B config.method 그룹, eval의 ID·OOD/episode별 cumulative_return, mean_cost, cumulative_violation 및 train/updates별 train/loss.','']
    for name,arr in [('episodes',ep),('seeds',per),('contrasts',diff),('training',fit)]:
        (d/(name+'.md')).write_text('\n'.join(arr)+'\n')
    (d/'entries.json').write_text(json.dumps(jobs_out,allow_nan=False))
    assert len([v for v in paths if v.name.startswith(f'E{i}-')])==json.loads((d/'manifest.json').read_text())['expected_split_files']
    report(f'E{i}',lines+top,verdict,paths,lambda:jobs_out)
    return jobs_out

def review(i):
    content=[PLAN,out(i)/'draft.md',out(i)/'contrasts.md',REPO/'studies/families'/('success_fork.py' if i in FORK else 'success_train.py')]
    prompt='Review only, no commands. Critique protocol, confounds and result in Korean, 150 words.\n'
    prompt+='\n'.join(f.read_text().split('[로컬 W&B]')[0][:12000] for f in content)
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
