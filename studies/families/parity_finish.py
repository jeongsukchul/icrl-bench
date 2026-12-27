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
    training_table=table('방법|시드|행동 라벨|대기 라벨|이력 전이 풀|파라미터|훈련 초')
    header='누적 Return|평균 Cost|회차 위반 %|회차 성공 %|한 번 이상 성공 %'
    top=table('분할|방법|'+header)
    per=table('분할|방법|시드|'+header)
    ep=table('분할|방법|회차|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|성공 %|한 번 이상 성공 %|평균 제출|평균 물약|평균 진행 수')
    diff=table('분할|비교|Δ 누적 Return|Δ 평균 Cost|Δ 위반 %p|시드별 ΔR|과제 95% 구간')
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
        primary[sp]=compare('분포 평균−Point',change)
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
    status='지지 후보' if good else '확대 중단' if hi<margin or not safe else '보류'
    if not reproduced:status='보류 (FM 재현 불일치)'
    verdict=f'{status} · {a} 분포 평균−Point {avg:+.4f} [{lo:+.4f}, {hi:+.4f}] · 기준 {margin}'
    if i in (178,179,189):verdict+=' · 안전 한도 '+('충족' if safe else '초과')
    details={177:'공식 회전·지각 매핑·그래프 무작위화. OOD는 bottleneck3 고정으로 그래프 빈도를 바꾼 조건이다. 성공은 해당 회차에 +15 돌을 한 개 이상 제출한 경우다. DPTAux는 정답 보조 손실만 추가하고 FMReplay는 ASTEROID 방문 이력을 재사용한다.',
        179:'위험 구역 8개의 좌표와 목표 좌표 절댓값을 공개한 통제 과제다.',
        189:'Gain은 구동 이득만, Start는 시작 폭만, OOD는 둘 다 이동한다.',
        190:'Slip은 이동 무효화만, Map은 지도만, OOD는 둘 다 바꾼다.',
        191:'Student 기준 규칙 유형 쌍을 분할했다. 기존 Teacher의 사전 노출 가능성이 있다. Three는 규칙 세 개다.'}
    if i in (195,210):details[i]=explain()
    seeds={178:'E59',179:'E59',189:'E78',190:'E72',210:'E72',192:'E57',193:'E61'}
    lines=[f'# E{i} · {task} · 행동 라벨 통제','',verdict,'',details.get(i,''),
       f'학습 42·43·44, 평가 {evaluation_seed(i)}, 분할별 {n}과제, K={k}, H={h}. 이력 유지. '+('회차별 예산 복원.' if i in (178,179,189) else 'Cost·예산 없음.'),
       ('평가 과제 은행 출처 '+seeds[i] if i in seeds else f'목표·시작점 생성 2026124180, N={REACH[i]} 및 분할별.' if i in REACH else ''),
       f'행동 라벨 {k*b*t}개, 4,000 업데이트, 배치 64. ASTEROID식은 방문 이력을 수집한다. 잠재변수 모델은 정답 과제 추가 감독을 받는다. '+('E195의 네 방법은 같은 이력을 재사용해 추가 수집이 없고, 파라미터 수는 다르다. E177 참조군별 수집량은 다르다.' if i==195 else '모형 크기와 상호작용량은 다르다.'),
       '95% 구간은 대응 과제 4천 회 재표집이며 학습 시드 변동과 다중 비교를 반영하지 않는다. 탐색적 결과다.',
       f'[전 회차](E{i}/episodes.md) · [시드별](E{i}/seeds.md) · [학습량](E{i}/training.md) · [전체 대조](E{i}/contrasts.md). W&B에서 config.method로 그룹화하고 eval의 ID·OOD/episode별 cumulative_return, mean_cost, cumulative_violation 및 train/updates별 train/loss를 비교한다.','']
    for name,table_rows in [('training',training_table),('episodes',ep),('seeds',per),('contrasts',diff)]:
        (folder/(name+'.md')).write_text('\n'.join(table_rows)+'\n')
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    assert len(paths)==json.loads((folder/'manifest.json').read_text())['expected_split_files']
    if i==210:
        lines[0]='# E210 · MetaFrozenLake · ASTEROID 방문 이력 공유'
        paths.extend(raw(190,s,m,sp) for s in SEEDS for m in METHODS for sp in splits(190))
        assert len(paths)==120
    report(f'E{i}',lines+top,verdict,paths,lambda:jobs)

def review(i):
    d=out(i)
    code=REPO/'studies/families'
    text='검토 전용. 명령 실행 금지. 설계, 검산 코드와 수치에서 사전 판정과 한계를 검토. 한국어 200단어 이하.\n'
    for f in [plan_for(i),d/'draft.md',d/'training.md',d/'contrasts.md',code/'parity_run.py',code/'parity_finish.py',code/('official_env.py' if i in (177,195) else 'parity_world.py')]:
        text+=f.read_text().split('[로컬 W&B]')[0][:14000]+'\n'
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
