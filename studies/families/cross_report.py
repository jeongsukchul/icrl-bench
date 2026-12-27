"""Paired, source-stratified evaluation. The statistical unit is the world."""
import fcntl
import json
import subprocess
import time
import traceback
from itertools import product

import numpy as np

from cross_success import (A, BASE, DONORS, E, ES, H, K, METHODS, N, OLD, PLAN,
                           SEEDS, SPLITS, cell, digest, guard, modeldir, original,
                           out, prefix, FIELDS)
from results import ROOT, curves, note
from commit_report import metrics
from intervention_report import table, line, fmt
from shape_publish import package, report
from length_finish import pending, publish

D = out(E)
KEY = f'E{E}'
CASES = list(product(METHODS, METHODS, SEEDS))
TRIO = 'cumulative_return mean_cost cumulative_violation'
COLUMNS = '누적 Return|평균 Cost|회차 위반 %'


def read(d, m, s, sp):
    base = original(BASE, s, d, sp)
    if d == A:
        x = original(OLD, s, m, sp)
        tape = original(OLD, s, A, sp)
    else:
        with np.load(cell(s,d,m,sp)) as f:
            x = dict(f)
        assert x['protocol'] == digest(PLAN) and x['donor'] == d
        with np.load(cell(s,d,d,sp)) as f:
            tape = {'stamp': f['stamp']}
    assert x['seed'] == s and x['method'] == m and x['eval_seed'] == ES and x['split'] == sp
    for a in x.values():
        if a.dtype.kind in 'fc':
            assert np.isfinite(a).all()
    common = prefix(base['success'])
    for field in ('world','starts','budget'):
        np.testing.assert_array_equal(x[field], base[field])
    np.testing.assert_array_equal(x['stamp'], tape['stamp'])
    np.testing.assert_array_equal(x['common'], common)
    np.testing.assert_array_equal(prefix(x['success']), common)
    assert (x['budget']==0).all() and x['budget'].shape == (N,)
    assert ((x['length']>0)&(x['length']<=H)).all()
    assert np.isin(x['cost'], [0,1]).all()
    np.testing.assert_array_equal(x['reward'], x['success'])
    for k in FIELDS:
        assert x[k].shape == (N,K)
        keep = slice(None) if d == m else common
        np.testing.assert_array_equal(x[k][keep], base[k][keep])
    return metrics(x)


def record(d,m,s,values):
    rows = [dict(episode=i+1) for i in range(K)]
    for sp, a in values.items():
        for key, seq in curves(a).items():
            for row,v in zip(rows,seq):
                row[sp+'/'+key]=float(v)
        for i,row in enumerate(rows):
            row[sp+'/episode']=i+1
    name = d+'To'+m
    meta,_ = package(KEY,'HiddenRoute cross success',A,name,s,rows,donor=d,recipient=m,
                     environment='HiddenRoute',eval_seed=ES,trials_per_split=N,K=K,H=H,
                     retained_history=True,evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),
                     source_experiment='E203' if d==A else 'E189',heuristic='switch after first success')
    meta['job_type']='eval'
    meta['config'].update(comparison_suite='HiddenRoute Cross Success',comparison_variable='donor x recipient',
                          training_budget='frozen evaluation')
    meta['tags']+=['donor-crossover','heuristic-switch','paired-eval','frozen','HiddenRoute']
    if d==A:
        meta['tags'].append('reused-control')
    return meta,rows


def next_result(a):
    # Last axis contains success in percent, cost and violation in percent.
    valid = a['post_opportunities']
    rows = np.arange(len(valid))
    idx = valid.argmax(1)
    y = np.stack([a[k][rows,idx] for k in ('success','cost','violation')],-1)
    return np.where(valid.any(1)[:,None],y,np.nan)


def interact(first, other, weights):
    # shape [seed,world,3]. Keep the intersection, not the union of successes.
    x = first-other
    mask = np.isfinite(x[...,0])
    n = mask.sum(1)
    # Missing intersections cannot establish the equal-seed contrast.
    den = weights @ mask.T
    numerator = weights @ np.nan_to_num(x[...,0]).T
    draws = numerator / np.where(den,den,np.nan)
    return n, np.nansum(x,axis=1)/np.where(n,n,np.nan)[:,None], draws.mean(1)


def interval(samples):
    if not np.isfinite(samples).any():return np.array([np.nan,np.nan])
    return np.nanquantile(samples,[.025,.975])


def describe(v):
    lo,hi=interval(v)
    return f'[{lo:+.3f}, {hi:+.3f}]'


def interaction_report(sp, nxt, weights, rows):
    def gap(d,left,right):
        return nxt[d,left]-nxt[d,right]
    def aggregate(title,items):
        ns,levels,sims=zip(*items)
        sd=np.mean(levels,0)
        val=sd.mean(0)
        sim=np.mean(sims,0)
        counts=' / '.join(','.join(map(str,n)) for n in ns)
        rows.append(line([sp,title,counts,*[f'{z:+.4f}' for z in val],describe(sim),
                          ', '.join(f'{z:+.2f}' for z in sd[:,0]),np.isnan(sim).sum()]))
        return dict(mean=val,seed=sd,ci=interval(sim),small=any(n.sum()<30 or not n.all() for n in ns))
    items = []
    for d in DONORS:
        test=interact(gap(A,A,'FM'),gap(d,A,'FM'),weights)
        items.append(test)
        aggregate(f'A−FM 격차 · A 수집−{d} 수집',[test])
    main=aggregate('주대조 A−FM 격차 · A 수집−나머지 5종 균등',items)
    aggregate('A−FM 격차 · A 수집−중립 4종 균등',items[:-1])
    for left in METHODS:
        parts=[interact(gap(left,left,r),gap(r,left,r),weights) for r in METHODS if r!=left]
        aggregate(left+' 자기 이력 상호작용',parts)
    return main


def rule(results,has_cost=True):
    o=results['OOD']
    v=o['mean'][0]
    lo,hi=o['ci']
    safe=all(r['mean'][1]<=.01 and r['mean'][2]<=1 for r in results.values())
    if any(r['small'] for r in results.values()):
        status='보류 · 교집합 부족'
    elif v>=5 and lo>0 and o['seed'][:,0].min()>0 and results['ID']['mean'][0]>=-5:
        status='수집자 의존 지지 후보'
    elif hi<5:
        status='해당 규모 확대 중단'
    else:
        status='보류'
    detail=f'{v:+.3f}%p [{lo:+.3f}, {hi:+.3f}]' if np.isfinite(v) else '산출 불가'
    safety='비용·예산 없음' if not has_cost else '상대 안전 판정 보류' if any(r['small'] for r in results.values()) else '상대 안전 한도 '+('충족' if safe else '초과, 안전 우위 보류')
    return f'{status} · OOD 다음 회차 성공률 격차의 차이 {detail} · 기준 +5%p · {safety}'


def build():
    cfg = guard()
    samples = np.random.default_rng(ES).integers(0,N,(4000,N))
    weights = np.stack([np.bincount(row,minlength=N) for row in samples]).astype(float)
    entries,paths=[],[]
    data={}
    for d,m,s in CASES:
        values={sp:read(d,m,s,sp) for sp in SPLITS}
        entries.append(record(d,m,s,values))
        for sp, value in values.items():
            paths.append(cell(s,d,m,sp))
            data[sp,d,m,s]=value
    assert len(paths)==len(set(paths))==cfg['expected_split_files']
    for s,m in product(SEEDS,METHODS):
        assert cfg['weights'][f'{s}/{m}']==digest(modeldir(BASE,s)/(m+'.msgpack'))
        for sp in SPLITS:
            ref=original(BASE,s,A,sp)
            x=original(BASE,s,m,sp)
            for key in ('starts','world','budget'):
                np.testing.assert_array_equal(x[key],ref[key])
    head='분할|수집|후속|'
    per=table(head+'시드|'+COLUMNS+'|분기 수|다음 성공 %|다음 Cost|다음 위반 %')
    ep=table(head+'회차|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 위반 %|성공 %|발견 %')
    summary=table(head+COLUMNS+'|발견 %|분기 수|첫 성공 후 회차 수|후속 성공 %|후속 Cost|후속 위반 %|다음 성공 %|다음 Cost|다음 위반 %')
    effects=table('분할|대조|교집합 수 (42,43,44)|ΔΔ 성공 %p|ΔΔ Cost|ΔΔ 위반 %p|성공률 차이 95% 구간|시드별 %p|무효 재표집 수')
    contrast=table('분할|수집|후속 비교|Δ 누적 Return|Δ 평균 Cost|Δ 위반 %p|시드별 ΔR|과제 95% 구간|Δ 다음 성공 %p|Δ 다음 Cost|Δ 다음 위반 %p')
    matrices=[]
    results={}
    displays=('전체 누적 Return / 평균 Cost / 회차 위반율','첫 성공 바로 다음 회차 성공률 / Cost / 위반율','첫 성공 이후 전체 회차 성공률 / Cost / 위반율')
    def triplet(arr):
        return ' / '.join(f'{x:.3f}' for x in arr)
    def fields(arr):
        return [f'{x:.4f}' for x in arr]
    for sp in SPLITS:
        totals, nxt, rates={},{},{}
        for d,m in product(METHODS,repeat=2):
            group=[data[sp,d,m,s] for s in SEEDS]
            pack={k:np.concatenate([a[k] for a in group]) for k in group[0]}
            first=np.stack([next_result(a) for a in group])
            nxt[d,m]=first
            for s,a,y in zip(SEEDS,group,first):
                per.append(line([sp,d,m,s,*fmt(curves(a),TRIO),np.isfinite(y[:,0]).sum(),*fields(np.nanmean(y,0))]))
            v=curves(pack)
            for i in range(K):
                ep.append(line([sp,d,m,i+1,*fmt(v,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success discovered',i)]))
            later=pack['post_opportunities']
            count=later.any(1).sum()
            assert count==np.isfinite(first[...,0]).sum() and count>0
            after=np.array([pack[key][later].mean() for key in ('success','cost','violation')])
            next_mean=np.nanmean(first,axis=(0,1))
            totals[d,m]=np.stack([pack['return'].sum(1),pack['cost'].mean(1),pack['violation'].mean(1)],-1).reshape(len(SEEDS),N,3)
            rates[d,m]=[totals[d,m].mean((0,1)),next_mean,after]
            summary.append(line([sp,d,m,*fmt(v,TRIO+' discovered'),count,later.sum(),*fields(after),*fields(next_mean)]))
        results[sp]=interaction_report(sp,nxt,weights,effects)
        for i,title in enumerate(displays):
            matrices+=['## '+sp+' · '+title,'']+table('수집 → 후속|'+'|'.join(METHODS))
            for d in METHODS:
                matrices.append(line([d]+[triplet(rates[d,m][i]) for m in METHODS]))
            matrices.append('')
        for d,m,b in product(METHODS,repeat=3):
            if m==b:
                continue
            delta=totals[d,m]-totals[d,b]
            next_delta=np.nanmean(nxt[d,m]-nxt[d,b],axis=(0,1))
            samples_delta=weights@delta[...,0].mean(0)/N
            contrast.append(line([sp,d,m+'−'+b,*fields(delta.mean((0,1))),
                                  ', '.join(fields(delta[...,0].mean(1))),describe(samples_delta),*fields(next_delta)]))
    verdict=rule(results)
    info=['# E211 · HiddenRoute · 첫 성공 이력 수집자와 후속 정책 교차','',verdict,'',
          '**[혼합 · 휴리스틱 포함]** 첫 성공 회차 종료 후 다음 회차부터 열 정책으로 바꾼다. 공통 이력만 넘기고 이후에는 각 정책이 독립적으로 행동한다. **[휴리스틱 · 학습 전용]** 정답 통로와 목표 방향으로 이동하는 전문가 라벨을 사용했다. 추정기는 통로 및 목표 추가 감독을 받았다.',
          '', '행은 수집자, 열은 후속 정책이다. 전체 성적에는 미발견 과제가 남는다. 다음 회차와 후속 성적은 19회 안에 발견한 과제에서만 계산한다. 후속 전체는 회차 수로 가중한다. 분기 수는 세 시드의 과제 수 합계다.',
          '', 'E189 모델 동결, 신규 학습 0. ASTEROID 수집 행은 E203 재사용이다. 시드 42·43·44, 평가 2026124189, ID·OOD 각각 256과제, K20 H75, 전 이력 유지, 매회 예산 0 복원. 같은 과제에서 시드별로 재사용하며 ID와 OOD를 분리한다.',
          '', '주대조는 후속 ASTEROID(A)와 FM의 다음 회차 성공률 격차를 A가 수집했을 때와 다른 5종이 수집했을 때 비교한다. 각 수집자 쌍이 모두 19회 안에 성공한 과제만 남겨 수집자와 시드를 균등 평균한다. 양수면 A 이력에서 A의 상대 성적이 높다. 분기 시점, 경로와 이력 길이의 차이가 남는다. 중립은 A와 FM을 제외한 4종이다. 자기 이력 상호작용은 정책마다 나머지 각 정책과 후속 격차를 구해 두 수집자 간 차이를 평균한다.',
          '', '95% 구간은 과제 단위 대응 재표집 4천 회로 계산했다. 학습 시드 불확실성과 다중 비교를 반영하지 않는다. 기존 개발 과제를 쓴 탐색적 진단이다.',
          '', '[1~20회차](E211/episodes.md) · [시드별](E211/seeds.md) · [전체 대응 대조](E211/contrasts.md) · [상호작용](E211/interactions.md) · [전체 수치](E211/summary.md)',
          '', 'W&B에서 config.donor로 필터한 후 config.recipient로 그룹화한다. ID와 OOD의 episode별 cumulative_return, mean_cost, cumulative_violation을 비교한다.',
          ''] + effects + [''] + matrices
    for name,arr in [('episodes',ep),('seeds',per),('contrasts',contrast),('interactions',effects),('summary',summary)]:
        (D/(name+'.md')).write_text('\n'.join(arr)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,allow_nan=False))
    report(KEY,info,verdict,paths,lambda:entries)
    return entries


def watch():
    from finalize import finalize
    while not all(cell(s,d,m,sp).is_file() for d,m,s in CASES for sp in SPLITS):
        time.sleep(8)
    entries=build()
    text='Read only. No commands. Review registered design, results and limitations, in Korean.\n'
    text+=PLAN.read_text()+'\n'+(D/'draft.md').read_text()[:7200]
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],
                         input=text,text=True,capture_output=True,timeout=90)
        (ROOT/'checks/E211-review.err').write_text(r.stderr+('' if r.returncode==0 else r.stdout))
        if r.returncode==0:
            (ROOT/'checks/E211-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as e:
        note('review unavailable',e)
    for _ in range(12):
        if not any(pending(e) for e in entries):
            break
        time.sleep(3)
    finalize(KEY,KEY)


if __name__=='__main__':
    with (ROOT/'logs/cross-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()
