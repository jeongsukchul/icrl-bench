"""Validate paired campaign arrays and publish per-seed curves to local W&B."""
import json
import sys
from functools import lru_cache
import numpy as np
from control_spec import *
from prefix_report import load as original
from shape_publish import package, report
from results import curves, csvout
from commit_report import metrics


@lru_cache(maxsize=160)
def load(i,s,m,sp):
    e=SOURCE[i]
    f=path(i,s,m,sp)
    _,n,k,h,*_=TASKS[e]
    if m in OLD or (i==101 and m=='FMStudent'):
        assert digest(f)==json.loads((out(e)/'check.json').read_text())['sha256'][f.name]
        d=original(e,s,'FM1Full' if m=='FMStudent' else m,sp)
    else:
        with np.load(f) as obj:
            d=dict(obj)
        assert (int(d['seed']),str(d['method']),str(d['split']),int(d['eval_seed']))==(s,m,sp,eval_seed(e))
        assert str(d['protocol'])==digest(SPEC)
    assert d['reward'].shape==d['success'].shape==d['length'].shape==(n,k)
    assert np.isin(d['success'],[0,1]).all()
    assert ((d['length']>=1)&(d['length']<=h)).all()
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind in 'fc')
    if e in (80,81):
        assert d['cost'].shape==(n,k) and d['budget'].shape==(n,) and (d['cost']>=0).all()
    if e==82:
        np.testing.assert_allclose(d['reward'],d['success']*(1-.9*d['length']/h),atol=2e-6)
    ref=original(e,s,'DPTFull',sp)
    for col in ('world','keys','starts','order','budget'):
        assert (col in d)==(col in ref)
        if col in ref:
            np.testing.assert_array_equal(d[col],ref[col])
            if s!=42:
                np.testing.assert_array_equal(d[col],original(e,42,'DPTFull',sp)[col])
    return d


def training(i,s,name):
    f=modeldir(i,s)/(name+'.json')
    data=json.loads(f.read_text())
    assert data['protocol']==digest(SPEC) and data['sha']==digest(f.with_suffix('.msgpack'))
    assert data['seed']==s and len(data['rows'])==40 and data['rows'][-1]['train/updates']==4000
    assert (data['rows'][-1]['train/student_steps']>0)==(name=='Adapt')
    return data


def jobs(i,partial=False):
    e=SOURCE[i]
    title,n,k,h,*_=TASKS[e]
    exp=f'E{i}'
    def wrapped(s,m,kind,rows):
        reused=m in OLD or (i==101 and m=='FMStudent')
        meta,_=package(exp,title+' goal control','FMStudent',m,s,rows,
            eval_seed=eval_seed(e),K=k,H=2 if e==90 else h,trials_per_split=n,retained_history=True,
            required_baselines=['DPT','ASTEROID'],environment=title,context_length=k*h,
            protocol_sha=digest(SPEC),addendum_sha=digest(CHECKS),evaluation_protocol=SPEC.name,
            source=f'E{e} Full' if reused else exp,privileged=m.startswith('Truth') or m=='Expert',
            estimator='FM' if 'FM' in m else 'Gaussian' if 'Gaussian' in m else 'Point' if 'Point' in m else 'none')
        meta.update(job_type=kind)
        if kind=='train':meta['id']+='train'
        meta['tags']+=['goal-control','compare-fm-gaussian']
        meta['config'].update(comparison_suite='Control-'+exp,comparison_variable='controller_estimator',
          training_budget=f'E{e} Full checkpoint reuse' if reused else 'shared 2000 + 2000, batch 64, frozen Full estimators',
          updates=rows[-1].get('train/updates',0))
        return meta,rows
    for s in SEEDS:
        for name in ('BC','Adapt'):
            if partial and not (modeldir(i,s)/(name+'.json')).exists():continue
            yield wrapped(s,name,'train',training(i,s,name)['rows'])
        for m in methods(i):
            if partial and not all(path(i,s,m,sp).exists() for sp in SPLITS):continue
            rows=[{} for _ in range(k)]
            for sp in SPLITS:
                v=curves(metrics(load(i,s,m,sp)))
                for t,row in enumerate(rows):
                    row[sp+'/episode']=t+1
                    row.update({sp+'/'+a:float(b[t]) for a,b in v.items()})
            yield wrapped(s,m,'eval',rows)


def upload(i):
    from e40_stream import main
    def missing():
        for meta,rows in jobs(i,True):
            if not (ROOT/'reports/wandb'/(meta['id']+'.json')).exists():
                yield meta,rows
    main(missing)


def contrast(i, scores, a, b, draws):
    rows=[]
    for sp in SPLITS:
        for key, values in scores[sp,a].items():
            delta=values-scores[sp,b][key]
            avg=delta.mean(0)
            lo,hi=np.percentile(avg[draws].mean(1),[2.5,97.5])
            rows.append(dict(split=sp,method=a,reference=b,metric=key,delta=avg.mean(),
                             lower=lo,upper=hi,wins=int((delta.mean(1)>0).sum()),
                             **{f's{s}':v for s,v in zip(SEEDS,delta.mean(1))}))
    return rows


def decision(rows, threshold):
    d={(row['split'],row['metric']):row for row in rows}
    r=d['OOD','return']
    if any(row['delta']>bound for (_,metric),row in d.items()
           for field,bound in [('cost',.5),('violation',1.)] if metric==field):
        return '안전 보류'
    if r['upper']<threshold or d['ID','return']['delta'] < -threshold:
        return '실용 기각'
    if (r['delta']>=threshold and r['wins']>=2 and r['lower']>0 and
        d['OOD','success']['delta']>=0):
        return '후속 후보'
    return '보류'


def train_table(i):
    log=['# 공유 제어기 학습량','',
         '두 분기는 앞 2,000회와 시연을 공유한다. 시간은 수집 시작부터 각 분기 저장까지의 누적 경과다. Adapt에는 BC 완료 시간도 포함된다.',
         f'[기존 정책과 추정기 학습량](../E{SOURCE[i]}/training.md)','',
         '|시드|방법|과제 행|파라미터|업데이트|시연 전이|추가 전이|누적 초|최종 손실|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in SEEDS:
        bc=training(i,s,'BC')
        for name in ('BC','Adapt'):
            d=training(i,s,name)
            assert d['tasks']==bc['tasks'] and d['rows'][:20]==bc['rows'][:20]
            row=d['rows'][-1]
            assert all(np.isfinite(list(r.values())).all() for r in d['rows'])
            log.append(f"|{s}|{name}|{len(d['tasks'])}|{d['parameters']}|4000|{row['train/expert_steps']}|{row['train/student_steps']}|{d['elapsed']:.2f}|{row['train/loss']:.6g}|")
    return log


def episode_tables(i,k,lines,methods,path,load):
    table=[]
    episodes=lines[:4]+['','|분할|시드|방법|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|성공 %|평균 성공 %|발견 %|',
                          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    fields='return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success mean_success discovered'.split()
    scores={}
    paths=set()

    def cell(c,t,names):
        return '|'.join(f'{c[name][t]:.4f}' if name in c else '—' for name in names)

    for sp in SPLITS:
        table+=['',f'## {sp}','','|방법|누적 Return|평균 Cost|회차 위반 %|평균 성공 %|발견 %|첫 성공 이후 성공 %|','|---|---:|---:|---:|---:|---:|---:|']
        for m in methods:
            by={}
            for s in SEEDS:
                paths.add(path(i,s,m,sp))
                by[s]=metrics(load(i,s,m,sp))
            scores[sp,m]={name:np.stack([v[name].sum(1) if name=='return' else v[name].mean(1)
                                        for v in by.values()]) for name in ('return','cost','violation','success') if name in by[42]}
            by['전체']={key:np.concatenate([v[key] for v in by.values()]) for key in by[42]}
            for s,v in by.items():
                c=curves(v)
                for t in range(k):
                    episodes.append(f'|{sp}|{s}|{m}|{t+1}|'+cell(c,t,fields)+'|')
            later=v['post_opportunities'].sum()
            post=f"{100*v['post_successes'].sum()/later:.3f}" if later else '—'
            table.append(f'|{m}|'+cell(c,-1,('cumulative_return','mean_cost','cumulative_violation','mean_success','discovered'))+f'|{post}|')

    return table,episodes,scores,paths


def build(i):
    guard(i)
    e=SOURCE[i]
    title,n,k,h,*_,threshold=TASKS[e]
    d=out(i)
    exp=f'E{i}'
    lines=[f'# {exp} · {title} 조건부 제어기 전이','',
           f'학습 42·43·44, 평가 {eval_seed(e)}, ID 및 OOD 각 {n}과제, K={k}, H={2 if e==90 else h}. 회차 간 유효 이력 유지.',
           '평균 Cost와 회차 위반율은 매회 예산을 복원해 산출했다.' if e in (80,81) else '이 과제에는 Cost와 위반 예산이 없다.',
           f'[전 회차와 시드](%s/episodes.md) · [대응 차이와 구간](%s/paired.csv) · [학습량](%s/training.md) · [기존 비교](E{e}.md) · [보완](%s/checks.md) · [설계 검토](../checks/E92-101-design.md)' % ((exp,)*4)]
    if e==90: lines.append('매 회차 한 결정 후 자동 제출하므로 FMStudent는 FM1Full과 같다. OOD는 규칙 제시 순서가 다르다.')
    table,episodes,scores,paths=episode_tables(i,k,lines,methods(i),path,load)
    comparisons=[('BCFM','FMStudent'),('AdaptFM','BCFM')]
    pairs=comparisons+[(a,b) for a in NEW+('FMStudent',) for b in ('DPTFull','ASTEROIDFull','FM1Full')]
    pairs+=[(c+'FM',c+m) for c in ('BC','Adapt') for m in ('Point','Gaussian')]
    pairs+=[('Adapt'+m,'BC'+m) for m in ('Point','Gaussian')]
    draws=np.random.default_rng(eval_seed(e)).integers(n,size=(2000,n))
    records=[]
    for a,b in pairs:
        rows=contrast(i,scores,a,b,draws)
        records+=rows
        if (a,b) not in comparisons:continue
        result=decision(rows,threshold)
        if (a,b)==comparisons[0]:verdict=result
        label='원판정' if (a,b)==comparisons[0] else '보조 판정'
        r=next(v for v in rows if v['split']=='OOD' and v['metric']=='return')
        lines+=['',f"**{label} {result}** · {a} − {b} · OOD Δ누적 Return {r['delta']:+.4f} [95% {r['lower']:+.4f}, {r['upper']:+.4f}], 양수 {r['wins']}/3, 문턱 {threshold}.",
                '시드별 ΔReturn '+', '.join(f"{s} {r[f's{s}']:+.4f}" for s in SEEDS)+'.']
        for sp in SPLITS:
            lines.append('- '+sp+' '+' · '.join(f"Δ{v['metric']} {v['delta']:+.4f}" for v in rows if v['split']==sp))
    lines+=['','시드 평균 후 같은 평가 과제를 짝지어 2,000회 재표집했다. 성공과 위반 차이는 %p다. 시드 불확실성과 다중 비교를 반영하지 않은 개발 과제 결과다.',
            'DPTFull과 ASTEROIDFull은 이력으로 직접 행동을 출력한다. 기존 Full 행은 검산한 배열을 재사용했다. FMStudent는 기존 정책에 회차마다 FM 표본 하나를 고정한다.',
            'BC는 실제 훈련 과제 코드와 현재 관측에서 전문가 행동을 학습한다. Adapt는 2,000회 이후 정답 코드를 받은 제어기의 자체 방문 상태를 전문가가 재라벨링해 배치 절반에 넣는다. 추정 오차가 유발한 방문 분포까지 보정하지는 않는다.',
            '추정기만 전체 공개 이력을 읽고 각 회차 시작에 한 번 코드를 정한다. BC 또는 Adapt 내부에서 Point·Gaussian·FM은 제어기 가중치를 공유한다. Truth와 Expert는 특권 정보 진단이다. 제어기 구조와 시연 분포가 함께 바뀌므로 주대조만으로 FM의 고유 효과를 판단할 수 없다.']
    lines+=table+['',f'로컬 W&B에서 comparison_suite=Control-{exp}, job_type=eval, config.method로 그룹화한다. ID/episode 및 OOD/episode에 cumulative_return, mean_cost, cumulative_violation, mean_success를 표시한다. 학습은 train/updates와 train/loss를 본다.']
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    (d/'training.md').write_text('\n'.join(train_table(i))+'\n')
    csvout(d/'paired.csv',records)
    report(exp,lines,verdict,sorted(paths),lambda:jobs(i))


if __name__=='__main__':
    build(int(sys.argv[1]))
