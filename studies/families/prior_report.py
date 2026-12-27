"""Validate the two P0 studies and generate paired reports and local W&B curves."""
import json
import sys
from itertools import product

import numpy as np

from history_prior import (DIRECT, HEADS, METHODS, PLAN, SEEDS, SPLITS, digest,
                           out, path_for, test, validate, verify)
from commit_report import metrics
from results import curves
from shape_publish import package, report


def verdict(effect, safe):
    mean, low, high, seeds = effect[:4]
    if not safe:
        return '확대 중단 (안전 한도 초과)'
    if high < .5:
        return '확대 중단 (실용 문턱 미달)'
    if mean >= .5 and low > 0 and min(seeds) > 0:
        return 'P1 검토 후보'
    return '보류'


def build(i):
    src = verify(i)
    task, env = ('HiddenRoute', 81) if i == 141 else ('DarkPoint', 80)
    label = f'E{i}'
    folder = out(i)
    anchors, values, paths, jobs = {}, {}, [], []
    fields = ['world', 'starts' if i == 141 else 'keys', 'budget']
    for s, m in product(SEEDS, METHODS):
        rows = [dict(episode=t+1) for t in range(20)]
        for sp in SPLITS:
            path = path_for(i, s, m, sp)
            paths.append(path)
            with np.load(path) as f:
                assert f['seed'] == s and f['split'] == sp and f['method'] == m
                assert f['eval_seed'] == test(src)
                for name in fields:
                    np.testing.assert_array_equal(anchors.setdefault((sp, name), f[name]), f[name])
                r, c, l = f['reward'], f['cost'], f['length']
                assert r.shape == c.shape == l.shape == (256, 20)
                assert np.isfinite(c).all() and (c >= 0).all() and np.isin(r, [0,1]).all()
                assert ((l >= 1) & (l <= 75)).all()
                np.testing.assert_array_equal(r, f['success'])
                if m not in DIRECT:
                    assert f['task'] == env and np.isfinite(f['executed']).all()
                    np.testing.assert_allclose(f['step_reward'].sum(2), r, atol=1e-4)
                    np.testing.assert_allclose(f['step_cost'].sum(2), c, rtol=1e-5)
                if m.startswith('Prior'):
                    validate(i, s, m, sp, f)
                d = metrics(f)
                d['missed'] = (d['post_opportunities'] & (r==0)).astype(float)
                d['pre_violation'] = d['violation'] * ~d['post_opportunities']
                d['post_violation'] = d['violation'] * d['post_opportunities']
                values[sp,m,s] = d
                cv = curves(d)
                for t, row in enumerate(rows):
                    row.update({sp+'/'+key:float(v[t]) for key,v in cv.items()})
                    row[sp+'/episode'] = t+1
        meta,_ = package(label, task+' 확인값 보존과 이력', 'PriorFM', m, s, rows,
                         environment=task, eval_seed=test(src), K=20, H=75, trials_per_split=256,
                         retained_history=True, protocol_sha=digest(PLAN), evaluation_protocol=PLAN.name,
                         required_baselines=list(DIRECT), source_files=[a.name for a in paths[-2:]])
        meta['job_type'] = 'eval'
        meta['config'].update(comparison_suite='HistoryPrior-'+label, comparison_variable='estimator_history',
                              training_budget='frozen evaluation, 0 updates', research_topic='evidence-retention',
                              teacher='E93 Adapt' if i==141 else 'E92 Adapt',
                              estimator=m.removeprefix('Write').removeprefix('Prior'),
                              history_mode='direct' if m in DIRECT else 'empty' if m.startswith('Prior') else 'full')
        meta['tags'] += ['evidence-retention','full-vs-empty',task]
        jobs.append((meta,rows))
    assert len(set(paths)) == 60 and len(jobs) == 30

    def fmt(xs):
        return '|'.join(f'{x:.4f}' for x in xs)+'|'

    def summary(d):
        r = d['return']
        return fmt([r.sum(-1).mean(), d['cost'].mean(), d['violation'].mean(),
                    d['discovered'][...,4].mean(), d['discovered'][...,-1].mean(),
                    d['missed'].sum(-1).mean(), d['pre_violation'].mean(), d['post_violation'].mean()])

    header = '누적 Return|평균 Cost|회차 위반 %|5회 내 발견 %|20회 내 발견 %|발견 후 실패 수|발견까지 위반 %p|발견 뒤 위반 %p|'
    lines = ['|분할|방법|'+header,'|'+'---|'*10]
    seeds = ['|분할|방법|시드|'+header,'|'+'---|'*11]
    ep = ['|분할|방법|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|성공 %|누적 회차 성공 %|한 번 이상 성공 %|','|'+'---|'*13]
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
    lines += ['', '|분할|비교|Δ 누적 Return|지도 95%|42 / 43 / 44|Δ 평균 Cost|Δ 위반 %p|','|'+'---|'*7]
    main = {}
    mix = np.random.default_rng(test(src)).multinomial(256,np.ones(256)/256,size=4000)/256
    for sp in SPLITS:
        def contrast(title, array):
            r,c,v = array
            ds = r.mean(1)
            lo,hi = np.quantile(mix@r.mean(0),[.025,.975])
            runs = ' / '.join(f'{u:+.4f}' for u in ds)
            lines.append(f'|{sp}|{title}|{r.mean():+.4f}|{lo:+.4f} ~ {hi:+.4f}|{runs}|{c.mean():+.4f}|{v.mean():+.4f}|')
            return r.mean(),lo,hi,ds,c.mean(),v.mean()
        gains = {h:rv[sp,'Write'+h]-rv[sp,'Prior'+h] for h in HEADS}
        pooled = np.mean([gains[h] for h in ('Gaussian','GMM4','FM')],0)
        main[sp] = contrast('Write − Prior (분포 3종 평균)',pooled)
        contrast('분포 3종 이력 효과 − Point 이력 효과',pooled-gains['Point'])
        for h in HEADS:
            contrast('Write − Prior '+h,gains[h])
        for m in METHODS:
            if m not in DIRECT:
                for direct in DIRECT:
                    contrast(m+' − '+direct,rv[sp,m]-rv[sp,direct])
    limits = {sp:max(.01,anchors[sp,'budget'].mean()*.05) for sp in SPLITS}
    safe = all(main[sp][4]<=limits[sp] and main[sp][5]<=1 for sp in SPLITS)
    decision = verdict(main['OOD'],safe)
    front = [f'# {label} · {task} 확인값 보존 뒤 이력의 가치','',
             f'{decision}. 분포 3종 평균 Write−Prior OOD 누적 Return {main["OOD"][0]:+.4f} [{main["OOD"][1]:+.4f}, {main["OOD"][2]:+.4f}], ID {main["ID"][0]:+.4f}. 실용 문턱 0.5.',
             '양쪽 분할에서 위반율 증가 한도는 1%p다. 평균 비용 증가 한도는 '+', '.join(f'{sp} {limits[sp]:.4f}' for sp in SPLITS)+'이다.',
             f'학습 42·43·44, 평가 {test(src)}, ID와 OOD 각 256개 공통 지도, K20 H75, 실제 이력은 회차 사이에 유지하고 예산은 매회 복원한다.',
             'Write는 실제 완료 이력을 추정기에 제공한다. Prior는 추정기에만 빈 접두를 준다. 둘 다 자기 실제 이력에서 확인한 값을 추정 후 덮어쓴다. 매회 한 코드, FM Euler16.',
             ('첫 안전 통과 후 통로, 첫 성공 후 도달 y를 유지한다.' if i==141 else '첫 성공 이후 센서 xy를 유지하고 위험 8곳을 계속 추정한다.'),
             f'E{src}의 모델과 Adapt 제어기 동결, 신규 학습 없음. 기존 Write와 직접 정책 DPTFull·ASTEROIDFull의 동일 지도 결과 재사용. 직접 정책에는 별도 수기 기억 규칙이 없다.',
             '위반 기여도는 전체 회차 수를 분모로 분해했다. 고정 모델에서 지도별 짝지은 4,000회 bootstrap. 개발 과제 재사용, 학습 시드 불확실성 및 다중비교 미반영.',
             f'[전 회차]({label}/episodes.md) · [시드별]({label}/seeds.md). W&B는 ID 또는 OOD/episode 대 cumulative_return, mean_cost, cumulative_violation, discovered를 비교한다.','']
    for file,table in [('episodes',ep),('seeds',seeds)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(label,front+lines,decision,paths,lambda:jobs)


if __name__ == '__main__':
    build(int(sys.argv[1]))
