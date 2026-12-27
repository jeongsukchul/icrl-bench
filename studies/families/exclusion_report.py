"""Paired evaluation & repeat diagnostics, E144."""
import json
from itertools import product
import numpy as np
from route_evidence import (METHODS, REPLAY, NEW, DIRECT, PLAN, SEEDS, SPLITS,
                            source, test, out, digest, raw, modeldir)
from prior_report import verdict
from commit_report import metrics
from results import curves
from shape_publish import package,report


def dark_repeat(a):
    xy = a['executed'][...,:2]*1.5
    near = np.linalg.norm(xy[:,:,None]-xy[:,None,:],axis=-1)<=.30
    hit = a['success'].astype(bool)
    eligible = (hit.cumsum(1)==hit)&(np.arange(20)>0)
    return (np.tril(near,-1).any(2)&eligible).sum(),eligible.sum()


def counts(flags):
    eligible,gate,badg,y,bady,outside,seen = np.moveaxis(flags,-1,0)
    assert not (seen&eligible).any()
    return np.array([(badg&gate).sum(),gate.sum(),(bady&y).sum(),y.sum(),
                     (eligible & (badg|bady)).sum(),eligible.sum(),(outside&eligible).sum()])


def pct(x,n):
    return f'{x/n*100:.2f}% ({x}/{n})' if n else '—'


def fmt(xs):
    return '|'.join(f'{v:.4f}' for v in xs)+'|'


def build():
    folder = out(144)
    assert digest(PLAN)==digest(folder/'registered.md')
    anchors,values,paths,jobs,repeats,dark = {},{},{},[],{},{}
    for s,m in product(SEEDS,METHODS):
        rows = [dict(episode=t+1) for t in range(20)]
        names = []
        for sp in SPLITS:
            path = source(141,s,m,sp) if m in DIRECT else raw(144,s,m,sp)
            paths[path.name] = path
            names.append(path.name)
            with np.load(path) as f:
                assert f['method']==m and f['split']==sp and f['seed']==s and f['eval_seed']==test(137)
                for field in ['world','starts','budget']:
                    np.testing.assert_array_equal(anchors.setdefault((sp,field),f[field]),f[field])
                r,c,l = f['reward'],f['cost'],f['length']
                assert r.shape==c.shape==l.shape==(256,20)
                assert not f['budget'].any() and np.isin(c,[0,1]).all() and np.isin(r,[0,1]).all()
                assert (r+c<=1).all() and ((l>=1)&(l<=75)).all()
                np.testing.assert_array_equal(r,f['success'])
                if m not in DIRECT:
                    assert f['protocol']==digest(PLAN) and f['actor_sha']==digest(modeldir(93,s)/'Adapt.msgpack')
                    for field in ['cost','reward']:
                        np.testing.assert_array_equal(f[field],f['step_'+field].sum(2))
                    flags = f['flags']
                    repeats[sp,m,s] = counts(flags)
                    if m in REPLAY:
                        old = source(141,s,m,sp)
                        paths[old.name] = old
                        with np.load(old) as ref:
                            for field in ['world','starts','budget','reward','cost','length','executed']:
                                np.testing.assert_array_equal(f[field],ref[field])
                        dp = source(142,s,m,sp)
                        paths[dp.name] = dp
                        with np.load(dp) as ref:
                            assert ref['eval_seed']==test(138)
                            dark[sp,m,s] = dark_repeat(ref)
                d = metrics(f)
                d['missed'] = (d['post_opportunities'] & (r==0)).astype(float)
                d['earlycost'] = c*~d['post_opportunities']
                d['latecost'] = c*d['post_opportunities']
                values[sp,m,s] = d
                cv = curves(d)
                for t,row in enumerate(rows):
                    row.update({sp+'/'+key:float(v[t]) for key,v in cv.items()})
                    row[sp+'/episode'] = t+1
        meta,_ = package('E144','HiddenRoute 실패 증거','Uniform',m,s,rows,
                         environment='HiddenRoute',eval_seed=test(137),K=20,H=75,trials_per_split=256,
                         retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,
                         required_baselines=list(DIRECT),source_files=names)
        meta['job_type']='eval'
        meta['config'].update(comparison_suite='RouteExclusion-E144',comparison_variable='evidence',
                              training_budget='frozen evaluation, 0 updates',research_topic='exclusion',
                              teacher='direct' if m in DIRECT else 'E93 Adapt')
        meta['tags']+=['exclusion','HiddenRoute']
        jobs.append((meta,rows))
    assert len(paths)==192 and len(jobs)==48

    def summary(d):
        return fmt([d['return'].sum(-1).mean(),d['cost'].mean(),d['violation'].mean(),
                    d['discovered'][...,4].mean(),d['discovered'][...,-1].mean(),
                    d['missed'].sum(-1).mean(),d['earlycost'].sum(-1).mean(),d['latecost'].sum(-1).mean()])

    head = '누적 Return|평균 Cost|회차 위반 %|5회 내 발견 %|20회 내 발견 %|발견 후 실패 수|발견까지 비용 합|발견 뒤 비용 합|'
    lines = ['|분할|방법|'+head,'|'+'---|'*10]
    seeds = ['|분할|방법|시드|'+head,'|'+'---|'*11]
    ep = ['|분할|방법|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|성공 %|누적 회차 성공 %|한 번 이상 성공 %|','|'+'---|'*13]
    diag = ['|분할|방법|배제 통로 재제안|배제 y 재제안|이전 실패 후 어느 한 축 모순|y 사전범위 밖|DarkPoint 실패 제안 근접|','|'+'---|'*7]
    rv = {}
    for sp,m in product(SPLITS,METHODS):
        d = {k:np.stack([values[sp,m,s][k] for s in SEEDS]) for k in values[sp,m,42]}
        lines.append(f'|{sp}|{m}|'+summary(d))
        for s in SEEDS:
            seeds.append(f'|{sp}|{m}|{s}|'+summary(values[sp,m,s]))
        cv = curves({key:v.mean(0) for key,v in d.items()})
        for t in range(20):
            cols = ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost',
                    'cumulative_violation','success','mean_success','discovered')
            ep.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] for a in cols))
        rv[sp,m] = np.stack([d['return'].sum(2),d['cost'].mean(2),d['violation'].mean(2)])
        if m in DIRECT: continue
        a,b,c,f,x,n,v = np.sum([repeats[sp,m,s] for s in SEEDS],0)
        dp = pct(*np.sum([dark[sp,m,s] for s in SEEDS],0)) if m in REPLAY else '—'
        diag.append(f'|{sp}|{m}|{pct(a,b)}|{pct(c,f)}|{pct(x,n)}|{pct(v,n)}|{dp}|')
    lines += ['', '|분할|비교|Δ 누적 Return|지도 95%|42 / 43 / 44|Δ 평균 Cost|Δ 위반 %p|','|'+'---|'*7]
    tests = {}
    mix = np.random.default_rng(test(137)).multinomial(256,np.ones(256)/256,size=4000)/256
    for sp in SPLITS:
        for m,ref in [('PosteriorWrite',r) for r in METHODS if r!='PosteriorWrite']+[
                ('GateOnly','Uniform'),('YOnly','Uniform'),('PosteriorAll','PosteriorWrite')]:
            r,c,v = rv[sp,m]-rv[sp,ref]
            ds = r.mean(1)
            lo,hi = np.quantile(mix@r.mean(0),[.025,.975])
            runs = ' / '.join(f'{u:+.4f}' for u in ds)
            lines.append(f'|{sp}|{m} − {ref}|{r.mean():+.4f}|{lo:+.4f} ~ {hi:+.4f}|{runs}|{c.mean():+.4f}|{v.mean():+.4f}|')
            tests[sp,m,ref] = (r.mean(),lo,hi,ds,c.mean(),v.mean())
    decisions = []
    for ref in ['Uniform','GateOnly']:
        d = [tests[sp,'PosteriorWrite',ref] for sp in SPLITS]
        safe = all(t[4]<=.01 and t[5]<=1. for t in d)
        result = verdict(d[1],safe).replace('P1 검토 후보','통과')
        decisions.append(result)
        if result!='통과':break
    decision = '무작위 대비 '+decisions[0] + (' · 통로 배제 대비 '+decisions[1] if len(decisions)>1 else '')
    front = ['# E144 · HiddenRoute 실패 증거와 사후표본','',decision+'.',
             '주 비교 PosteriorWrite − Uniform, 통과 시 PosteriorWrite − GateOnly. OOD 누적 Return +0.5 이상, 지도 구간 하한 양수, 세 시드 모두 양수, ID와 OOD 각각 평균 Cost 증가 ≤0.01 및 위반율 증가 ≤1%p.',
             '학습 시드 42·43·44, 평가 2026123130, ID와 OOD 각 공통 256지도, K20 H75, 회차 간 이력 유지, 매회 예산 0 복원. 지도 단위 짝지은 4000회 bootstrap. 개발 지도 재사용, 학습 시드 불확실성 미포함.',
             'E93 Adapt 동결. Uniform은 매회 균등, GateOnly는 비용으로 배제된 통로 제거, YOnly는 무보상 도달점과 모순되는 y 제거, PosteriorWrite는 양쪽 적용. 모두 첫 안전 통로와 첫 성공 위치 y를 보존한다.',
             'PosteriorAll은 성공 후에도 y의 사후분포에서 재추출한다. Truth는 정답 입력 진단이다. 직접 행동 대조 DPTFull과 ASTEROIDFull에는 이 제어기와 수기 기억이 없다. Write는 전체 이력, Prior는 빈 접두로 추정한 뒤 확인값을 저장한다.',
             '새 학습은 없다. 열거와 구간 계산은 알려진 환경 규칙을 이용한다. 사후표본은 Bayes 최적 정책을 보장하지 않는다. 평균 비용과 위반율은 이 환경에서 비례한다.',
             '[전 회차](E144/episodes.md) · [시드별](E144/seeds.md). W&B에서 ID 또는 OOD/episode 대비 cumulative_return, mean_cost, cumulative_violation, discovered를 비교한다.','']
    lines+=['','## 최초 성공 전 반복 진단','',
            '각 축은 해당 축이 일부 배제되고 아직 통과 또는 성공으로 고정되지 않은 회차가 분모다. 어느 한 축 모순과 사전범위 이탈은 이전 실패가 있는 발견 전 회차 전체가 분모다. y 범위 이탈 자체는 재제안에 넣지 않는다. 표의 분모는 정책마다 다르다.',
            'DarkPoint는 E142 자료의 제안 거리 ≤0.30만 측정했다. 평가 2026123131, ID·OOD 각 256, 같은 세 시드, K20 H75 이력 유지. 앞선 실패 제안과 가까운 것만으로 실제 방문 또는 배제를 알 수 없다.','',*diag]
    for file,table in [('episodes',ep),('seeds',seeds)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report('E144',front+lines,decision,list(paths.values()),lambda:jobs)


if __name__=='__main__':
    build()
