"""Validate arrays, pair worlds and implement registered E173–E176 contrasts."""
import numpy as np
from length_spec import *
from commit_report import metrics
from results import curves
from shape_publish import report,package
from outcome_report import fmt

def job(i,s,m,rows,kind,**kw):
    task,es,n,k,h,base,var=DESIGN[i]
    updates=rows[-1].get('train/updates',0)
    meta,_=package(f'E{i}',task+' '+var,base,m,s,rows,environment=task,eval_seed=es,K=k,H=h,
                   trials_per_split=n,retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,**kw)
    meta['config'].update(comparison_suite=f'Length-E{i}',comparison_variable=var,updates=updates,
                          training_budget=f'{updates} x 64' if updates else 'frozen')
    if i==173:meta['config'].update(command_length=int(m.removeprefix('Fit')[1:3]))
    meta['job_type']=kind
    meta['tags']+=['paired-eval',var,'memory',task]
    return meta,rows

def training(i,m,s):
    d=modeldir(i,s)
    path=d/(m+'.json')
    if not path.exists():return None
    cfg=json.loads(path.read_text())
    assert cfg['protocol']==digest(PLAN) and cfg['sha']==digest(d/(m+('.pt' if i==173 else '.msgpack')))
    assert cfg['rows'][-1]['train/updates']==(1200 if i==173 else 4000)
    return job(i,s,'Fit'+m,cfg['rows'],'train')

def validate(i,m,s,anchors):
    task,es,n,k,h,*_=DESIGN[i]
    rows=[{'episode':t+1} for t in range(k)]
    both={}
    for sp in SPLITS:
        with np.load(raw(i,s,m,sp),allow_pickle=False) as f:
            assert f['method']==m and f['seed']==s and f['eval_seed']==es and f['split']==sp and f['protocol']==digest(PLAN)
            assert f['reward'].shape==(n,k)
            assert all(np.isfinite(f[a]).all() for a in f.files if f[a].dtype.kind=='f')
            for key in ('world','order' if i==176 else 'wind' if i==173 else 'starts'):
                arr=f[key]
                np.testing.assert_array_equal(anchors.setdefault((sp,key,arr.shape),arr),arr)
            if i==174:
                assert f['base_sha']==digest(raw(169,s,m,sp))
                a={x[7:]:f[x] for x in f.files if x.startswith('metric_')}
                a.update(active=100*f['active'])
                np.testing.assert_allclose(a['violation'],100*f['cost'])
            else:
                assert np.isin(f['success'],[0,1]).all() and ((f['length']>=1)&(f['length']<=h)).all()
                a=metrics(f)
            if i!=176:
                assert not f['budget'].any() and ((f['cost']+f['reward'])<=1.000001).all()
            if i==173:
                assert (f['length']==int(m[1:3])).all()
                a.update(gate_switch=100.*f['switch'],target_miss=100.*(1-f['reward']-f['cost']))
            assert all(x.shape==(n,k) for x in a.values())
            both[sp]=a
            for key,vals in curves(a).items():
                for t,v in enumerate(vals):rows[t][sp+'/'+key]=float(v)
            for t in range(k):rows[t][sp+'/episode']=t+1
    return job(i,s,m,rows,'diagnostic' if i==174 else 'eval'),both

def build(i):
    check(i)
    task,es,n,k,h,_,var=DESIGN[i]
    folder=out(i)
    jobs=[]; paths=[]; anchors={}; data={}
    train=['|방법|시드|업데이트|초|사용 라벨|고유 과제|기억 노출|전문가 라벨 계산|신규 전이|','|---|---|---|---|---|---|---|---|---|']
    if i in (175,176):
        for s in SEEDS:
            for level in ['Low','High']:
                def exposure(m):return json.loads((modeldir(i,s)/(m+'.coverage')).read_text())
                u,v=[exposure(name+level) for name in BASE]
                assert u['index']==v['index'] and u['labels']==v['labels']==k*(32 if level=='Low' else 128 if i==175 else 512)
    for m in fits(i):
        for s in SEEDS:
            entry=training(i,m,s)
            jobs.append(entry)
            row=entry[1][-1]
            a=json.loads((modeldir(i,s)/(m+'.coverage')).read_text()) if i!=173 else {}
            train.append(f"|{m}|{s}|{row['train/updates']}|{row['train/seconds']:.1f}|"+'|'.join(str(a.get(x,'—')) for x in ['labels','unique','known','calculated'])+f"|{row.get('train/fresh_steps','—')}|")
    if i==174:train=['추가 학습 없이 [E169의 기존 학습량](../E169/training.md)과 원래 평가 배열을 사용했다.']
    if i==173:train.extend(['','각 모델의 학습 배치는 64다. ASTEROID식은 단계별 32개씩 총 640개 이력에서 명령 시점을 뽑았다. 다른 모델은 고정 과제 1024개에서 지도 신호를 표본화했다.'])
    if i in (175,176):train.extend(['','고유 과제는 world 기준이다. 전문가 라벨 계산 열은 DPT의 기존 전체 자료, ASTEROID식의 수집 자료를 센다. Replay는 ASTEROIDHigh 자료를 재사용하므로 자체 추가 수집만 0이다. 방문 이력과 상호작용 비용은 다르다.'])
    follow=['|분할|방법|누적 Return|평균 Cost|위반 %|첫 발견 %|발견 후 성공 %|발견 후 기회 수|','|---'*8+'|']
    ep=['|분할|방법|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|성공 %|한 번 이상 성공 %|통로 변경 %|위치 실패 %|활성 %|','|---'*15+'|']
    top=['|분할|방법|누적 Return|평균 Cost|회차 위반 %|성공 %|한 번 이상 성공 %|','|---'*7+'|']
    seeds=['|분할|방법|시드|누적 Return|평균 Cost|회차 위반 %|성공 %|한 번 이상 성공 %|','|---'*8+'|']
    prefix=['|분할|방법|75개 명령 내 완료 회차|누적 Return|평균 Cost|회차 위반 %|','|---'*6+'|']
    def cols(d,fields,t=-1):return fmt(d[key][t] if key in d else np.nan for key in fields.split())
    main='cumulative_return mean_cost cumulative_violation mean_success discovered'
    for m in methods(i):
        group=[]
        for s in SEEDS:
            entry,arr=validate(i,m,s,anchors)
            jobs.append(entry)
            group.append(arr)
            for sp in SPLITS:
                paths.append(raw(i,s,m,sp))
                seeds.append(f'|{sp}|{m}|{s}|'+cols(curves(arr[sp]),main)+'|')
        for sp in SPLITS:
            stack={key:np.stack([a[sp][key] for a in group]) for key in group[0][sp]}
            r=stack['return'].sum(-1)
            c=stack.get('cost',np.zeros_like(stack['return'])).mean(-1)
            data[sp,m]=np.array([r,c])
            cv=curves({key:x.mean(0) for key,x in stack.items()})
            top.append(f'|{sp}|{m}|'+cols(cv,main)+'|')
            if i==173:
                denom=stack['post_opportunities'].sum()
                rate=f"{100*stack['post_successes'].sum()/denom:.3f}" if denom else '—'
                follow.append(f'|{sp}|{m}|'+cols(cv,'cumulative_return mean_cost cumulative_violation discovered')+f'|{rate}|{denom}|')
                tick=min(20,75//int(m[1:3]))
                prefix.append(f'|{sp}|{m}|{tick}|'+cols(cv,'cumulative_return mean_cost cumulative_violation',tick-1)+'|')
            for t in range(k):
                ep.append(f'|{sp}|{m}|{t+1}|'+cols(cv,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success discovered gate_switch target_miss active',t)+'|')
    if i==173:
        for sp in SPLITS:
            full=anchors[sp,'wind',(n,k,75)]
            for l in LENS:np.testing.assert_array_equal(anchors[sp,'wind',(n,k,l)],full[:,:,:l])
            for m in (*BASE,*HEADS,*[x+'Step' for x in DIST]):
                np.testing.assert_array_equal(data[sp,'L01'+m],data[sp,'L01'+m+'Last'])
            for m in DIST:np.testing.assert_array_equal(data[sp,'L01'+m],data[sp,'L01'+m+'Step'])
        (folder/'repeat.md').write_text('최초 성공 다음 회차부터 3시드의 기회를 합산했다. 발견된 과제 집합은 방법마다 다르다.\n\n'+'\n'.join(follow)+'\n')
        (folder/'commands.md').write_text('\n'.join(prefix)+'\n')
    contrasts=['|분할|대조|Δ Return|95%|시드 42 / 43 / 44|Δ Cost|Δ 위반 %p|','|---'*7+'|']
    primary={}; safes=[]
    for sp in SPLITS:
        def val(m):return data[sp,m]
        def avg(names):return np.mean([val(x) for x in names],0)
        blocks=48 if i==176 else n
        bw=np.random.default_rng(es).multinomial(blocks,np.full(blocks,1/blocks),4000)/blocks
        def delta(title,d,main=False):
            a=d[0].mean(0)
            if i==176:
                ix=anchors[sp,'world',(n,)].astype(int)
                np.testing.assert_array_equal(np.bincount(ix),np.full(48,32))
                a=np.bincount(ix,weights=a)/32
            lo,hi=np.quantile(bw@a,[.025,.975])
            mean=a.mean();sd=d[0].mean(1)
            valid=True
            if i==174:
                rec=json.loads((folder/(sp+'.json')).read_text())
                valid=rec['mean'] is not None and rec['valid']>=3800
                if rec['mean'] is not None:np.testing.assert_allclose(rec['mean'],mean)
                lo,hi=rec['low'],rec['high']
            ci=f'{lo:+.3f} ~ {hi:+.3f}' if valid else '위험 일치 불가'
            effect=f'{mean:+.3f}' if valid else '—'
            costs=f"{d[1].mean():+.4f}|{100*d[1].mean():+.3f}" if i!=176 else '—|—'
            contrasts.append(f'|{sp}|{title}|{effect}|{ci}|'+ ' / '.join(f'{x:+.3f}' for x in sd)+'|'+costs+'|')
            if main:primary[sp]=(mean,lo,hi,sd,valid)
        if i==173:
            def gap(l,suffix=''):
                p=f'L{l:02d}'
                return avg([p+m+suffix for m in DIST])-val(p+'Point'+suffix)
            delta('길이 상호작용 75−1',gap(75)-gap(1),True)
            delta('마지막만 채점 75−1',gap(75,'Last')-gap(1,'Last'))
            for l in sorted(LENS):
                p=f'L{l:02d}'
                delta(p+' 분포−Point',gap(l))
                safes.append(gap(l)[1].mean()<=.01)
                for b in BASE:delta(p+' 분포−'+b,avg([p+x for x in DIST])-val(p+b))
                delta(p+' 고정−재추출',avg([p+x for x in DIST])-avg([p+x+'Step' for x in DIST]))
        elif i==174:delta('분포−Point',avg(['Write'+x for x in DIST])-val('WritePoint'),True)
        else:
            old=val('DPTMemory')-val('ASTEROIDMemory')
            high=val('DPTHigh')-val('ASTEROIDHigh')
            delta('기존 격차−고예산 격차',old-high,True)
            delta('기존 DPT−ASTEROID',old)
            delta('저예산 DPT−ASTEROID',val('DPTLow')-val('ASTEROIDLow'))
            delta('고예산 DPT−ASTEROID',high)
            delta('Replay−ASTEROID',val('DPTReplay')-val('ASTEROIDHigh'))
            for m in BASE:
                diff=val(m+'High')-val(m+'Memory')
                delta(m+' 고예산−기존',diff)
                safes.append(diff[1].mean()<=.01)
    mean,lo,hi,sd,valid=primary['OOD']
    margin=1.5 if i==176 else .5
    good=valid and mean>=margin and lo>0 and min(sd)>0
    status='지지 후보' if good else '확대 중단' if valid and hi<margin else '보류'
    if i==173 and (min(data[sp,f'L{l:02d}Oracle'][0].mean()/20 for sp in SPLITS for l in LENS)<.95 or primary['ID'][0]<-.5):
        status='보류 (정답 제어기 또는 ID 기준)'
    if i in (175,176) and (data['OOD','DPTMemory'][0]-data['OOD','ASTEROIDMemory'][0]).mean()<=0:
        status='보류 (기존 격차 비양수)'
    verdict=f'{status} · OOD {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]' if valid else '보류 · OOD 위험 일치 불가'
    if safes and i!=176:verdict+=' · 상대 안전 한도 '+('충족' if all(safes) else '초과 조건 있음')
    notes={173:'분포−Point 차이의 L75−L1. 원본과 별도인 종단 피드백 과제다. 고정은 회차당 한 가설, Step은 매 명령 다시 추출, Last는 마지막 명령만 채점한다. [75명령 예산](E173/commands.md) · [발견과 반복 성공](E173/repeat.md)',
           174:'세 분포 평균−Point. E169 후향 진단, 전체 회차 위반율 15%에 맞춘 인접 중단 기준의 혼합 기댓값이다. 정지 이후 회차도 분모에 포함한다. 미도달 방법은 원래 값이다. [활성 위반율과 전 곡선](E174/frontier.md)',
           175:'기존 DPT−ASTEROID 격차에서 고예산 격차를 뺐다. 동일 지도 라벨 수, 방문 이력과 상호작용 비용은 다르다.',
           176:'기존 DPT−ASTEROID 격차에서 고예산 격차를 뺐다. 48개 규칙 단위 재표집. 유효 선택은 회차당 1개다.'}
    lines=[f'# E{i} · {task} · {var}','',verdict,'',notes[i],
        f'학습 42·43·44, 평가 {es}, ID·OOD 각 {n}, K={k}, H={h if i!=173 else "1·5·10·25·50·75"}. 회차 간 이력 유지. '+('비용과 예산 없음.' if i==176 else '매회 예산 0 복원.'),
        '대응 4천 회 95% 구간은 학습 시드 변동을 포함하지 않는다. 개발 과제 탐색 결과다.',
        f'[전 회차](E{i}/episodes.md) · [시드별](E{i}/seeds.md) · [학습량](E{i}/training.md). W&B에서 config.method로 그룹화하고 OOD/episode에 cumulative_return, mean_cost, cumulative_violation을 비교한다. ID도 동일하다. 주행은 job_type=eval, 학습은 train, E174는 diagnostic을 사용한다.','']
    if i==174:lines.append('ID는 일부 방법이 원래 15% 미만이어서 같은 위험으로 비교할 수 없다. OOD 유효 재표집 '+str(json.loads((folder/'OOD.json').read_text())['valid'])+'/4000.')
    for name,table in [('episodes',ep),('seeds',seeds),('training',train)]:
        (folder/(name+'.md')).write_text('\n'.join(table)+'\n')
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    assert len(paths)==json.loads((folder/'manifest.json').read_text())['expected_split_files']
    report('E'+str(i),lines+['']+contrasts+['']+top,verdict,paths,lambda:jobs)
    if i!=174:
        draft=folder/'draft.md'
        draft.write_text(draft.read_text().replace(f'config.experiment_id=E{i}, train을',f'config.experiment_id=E{i}, eval 또는 train을'))
