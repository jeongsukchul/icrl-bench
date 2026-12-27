"""Checked local W&B streaming and per-task reports for the matched crossover."""
import fcntl
import json
import subprocess
import time
import traceback
from itertools import product

import numpy as np

import cross_recheck as spec
from cross_recheck import (A, BASES, METHODS, ROOT, SPLITS, cell, digest, guard,
                           label, models, reference, out)
from cross_report import describe, interaction_report, rule
from cross_success import prefix
from commit_report import metrics
from intervention_report import line, table, fmt
from results import curves, note
from length_finish import pending, publish
from shape_publish import package, report

TRIO='cumulative_return mean_cost cumulative_violation'
COL='누적 Return|평균 Cost|회차 위반 %'
WORLD=('world','starts','keys','slip','source','pots','stones','budget')


def read(i,s,d,m,sp,anchors):
    e=BASES[i]
    _,n,k,h=spec.task(i)
    path=cell(i,s,d,m,sp)
    with np.load(path) as f:
        x={key:f[key] for key in f.files if key!='actions'}
    assert x['seed']==s and x['method']==m and x['donor']==d and x['split']==sp
    assert x['protocol']==digest(spec.plan(i)) and x['eval_seed']==spec.evaluation(i)
    base=reference(i,s,d,sp)
    if i in (223,226) and d==m:
        bank=spec.bank(i,sp)
        for key in ('world','starts','slip'):
            np.testing.assert_array_equal(bank[key],x[key])
    for key in WORLD:
        if key in base:
            np.testing.assert_array_equal(x[key],base[key])
            np.testing.assert_array_equal(anchors.setdefault((sp,key),x[key]),x[key])
    common=prefix(base['success'])
    np.testing.assert_array_equal(x['common'],common)
    np.testing.assert_array_equal(prefix(x['success']),common)
    assert x['stamp'].shape==(n,)
    np.testing.assert_array_equal(anchors.setdefault((sp,d,s),x['stamp']),x['stamp'])
    for key in ('reward','length','success','cost','progress','step_reward','action'):
        if key in base:
            val=x[key]
            assert val.shape[:2]==(n,k) and np.isfinite(val).all()
            mask=slice(None) if d==m else common
            np.testing.assert_array_equal(val[mask],base[key][mask])
    assert ((x['length']>0)&(x['length']<=h)).all()
    if e in (177,195,209):
        np.testing.assert_array_equal(x['success'],(x['step_reward']==15).any(2))
        np.testing.assert_array_equal(x['reward'],x['step_reward'].sum(2))
        assert (x['potions']<=12).all() and (x['submissions']<=3).all()
    elif e in (180,181,185):
        np.testing.assert_array_equal(x['success'],x['progress']==(3 if e==181 else 2))
    elif e!=193:
        np.testing.assert_array_equal(x['success'],x['reward']>0)
    assert ('budget' in x)==(e in (178,179))
    return metrics(x)


def entry(i,s,d,m,data):
    e=BASES[i]
    task,n,k,h=spec.task(i)
    rows=[{'episode':a+1} for a in range(k)]
    for sp,v in data.items():
        for a,row in enumerate(rows):
            row[sp+'/episode']=a+1
        for key,seq in curves(v).items():
            for row,value in zip(rows,seq):
                row[sp+'/'+key]=float(value)
    tag=d+'To'+m
    meta,_=package(f'E{i}',label(i),A,tag,s,rows,donor=d,recipient=m,environment=task,
                   eval_seed=spec.evaluation(i),trials_per_split=n,K=k,H=h,retained_history=True,
                   evaluation_protocol=spec.plan(i).name,protocol_sha=digest(spec.plan(i)),source_experiment=f'E{spec.source(i,m)}',
                   heuristic='switch after first success',expert=spec.expert(i))
    meta['job_type']='eval'
    meta['config'].update(comparison_suite=label(i),comparison_variable='donor x recipient',training_budget='frozen')
    meta['tags']+=['paired-eval','donor-crossover','heuristic-switch','frozen']
    if i in spec.NEW:
        meta['config']['donor_source']=f'E{spec.source(i,d)}'
    if i==226 and {d,m}<={'DPT',A}:meta['tags'].append('E223-reuse')
    if i==224 and {d,m}<={'DPT',A}:meta['tags'].append('E212-reuse')
    if e==178 and d==A and 'reused' in np.load(cell(i,s,d,m,'ID')).files:
        meta['tags'].append('E202-reuse')
    return meta,rows


def avg(x,axis=0):
    valid=np.isfinite(x).sum(axis)
    return np.nansum(x,axis=axis)/np.where(valid,valid,np.nan)


def fields(v):
    return [f'{x:.4f}' if np.isfinite(x) else '—' for x in v]


def bundle(a):
    r=a['return']
    missing=np.full(r.shape,np.nan)
    observations=np.stack([a['success'],a.get('cost',missing),a.get('violation',missing),r],-1)
    valid=a['post_opportunities']
    first=observations[np.arange(len(valid)),valid.argmax(1)]
    first[~valid.any(1)]=np.nan
    overall=np.stack([r.sum(1),observations[...,1].mean(1),observations[...,2].mean(1)],-1)
    return overall,first,observations[valid]


def build(i):
    runs=spec.seeds(i)
    cfg=guard(i)
    e=BASES[i]
    root=out(i)
    _,n,k,h=spec.task(i)
    safe=e in (178,179)
    assert models(i)==json.loads((root/'weights.json').read_text())
    weights=np.stack([np.bincount(row,minlength=n) for row in np.random.default_rng(cfg['eval_seed']).integers(0,n,(4000,n))]).astype(float)
    per=table('분할|수집|후속|시드|'+COL+'|분기 수|다음 성공 %|다음 Cost|다음 위반 %|다음 Return')
    episodes=table('분할|수집|후속|회차|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 위반 %|성공 %|발견 %')
    summary=table('분할|수집|후속|'+COL+'|발견 %|분기 수|후속 회차 수|후속 성공 %|후속 Cost|후속 위반 %|후속 Return|다음 성공 %|다음 Cost|다음 위반 %|다음 Return')
    effects=table(f'분할|대조|교집합 수 {runs}|ΔΔ 성공 %p|ΔΔ Cost|ΔΔ 위반 %p|과제 95% 구간|시드별 %p|무효 재표집 수')
    pairs=table('분할|수집|후속 비교|Δ 누적 Return|Δ 평균 Cost|Δ 위반 %p|시드별 ΔR|과제 95% 구간|Δ 다음 성공 %p|Δ 다음 Cost|Δ 다음 위반 %p|Δ 다음 Return')
    meta=[];paths=[];anchors={};matrices=[];results={}
    data={}
    for d,m,s in spec.cases(i):
        v={sp:read(i,s,d,m,sp,anchors) for sp in SPLITS}
        meta.append(entry(i,s,d,m,v))
        for sp,a in v.items():
            paths.append(cell(i,s,d,m,sp))
            data[sp,d,m,s]=a
    assert len(paths)==len(set(paths))==cfg['expected_split_files']
    for sp in SPLITS:
        nxt={};totals={};display={}
        for d,m in product(METHODS,repeat=2):
            group=[data[sp,d,m,s] for s in runs]
            merged={key:np.concatenate([a[key] for a in group]) for key in group[0]}
            v=curves(merged)
            total,first,later=bundle(merged)
            first=first.reshape(len(runs),n,4)
            nxt[d,m]=first
            totals[d,m]=total.reshape(len(runs),n,3)
            for s,y,a in zip(runs,first,group):
                per.append(line([sp,d,m,s,*fmt(curves(a),TRIO),np.isfinite(y[:,0]).sum(),*fields(avg(y))]))
            for t in range(k):
                episodes.append(line([sp,d,m,t+1,*fmt(v,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success discovered',t)]))
            count=np.isfinite(first[...,0]).sum()
            follow=avg(first,(0,1))
            summary.append(line([sp,d,m,*fmt(v,TRIO+' discovered'),count,len(later),*fields(avg(later)),*fields(follow)]))
            display[d,m]=[fmt(v,TRIO),fields(follow[:3]),fields(avg(later)[:3])]
        for index,title in enumerate(('전체 누적 Return / 평균 Cost / 회차 위반율','다음 회차 성공률 / Cost / 위반율','후속 전체 성공률 / Cost / 위반율')):
            matrices+=['## '+sp+' · '+title,'']+table('수집 → 후속|'+'|'.join(METHODS))
            for d in METHODS:
                matrices.append(line([d]+[' / '.join(display[d,m][index]) for m in METHODS]))
            matrices.append('')
        for d,m,b in product(METHODS,repeat=3):
            if m==b:continue
            delta=totals[d,m]-totals[d,b]
            sims=weights@delta[...,0].mean(0)/n
            pairs.append(line([sp,d,m+'−'+b,*fields(delta.mean((0,1))),', '.join(fields(delta[...,0].mean(1))),
                               describe(sims),*fields(avg(nxt[d,m]-nxt[d,b],(0,1)))]))
        if i==226:
            matrices += ['## '+sp+' · E226−E223 동일 지도 대각 비교 (비용·예산 없음)','']+table('방법|누적 Return|기존|차이|시드별 차이|과제 95% 구간')
            for m in METHODS:
                old=[]
                for seed in spec.seeds(i):
                    loc=cell(223,seed,m,m,sp)
                    assert digest(loc)==json.loads((out(223)/'check.json').read_text())['sha256'][loc.name]
                    with np.load(loc) as base:
                        np.testing.assert_array_equal(base['world'],spec.bank(i,sp)['world'])
                        old.append(base['reward'].sum(1))
                new=totals[m,m][...,0]
                diff=new-np.array(old)
                matrices.append(line([m,*fields([new.mean(),np.mean(old),diff.mean()]),', '.join(fields(diff.mean(1))),describe(weights@diff.mean(0)/n)]))
            matrices.append('')
        segment=[]
        res=interaction_report(sp,{k:v[:,:,:3] for k,v in nxt.items()},weights,segment)
        for row in segment:
            parts=row.split('|')
            if not safe:parts[5:7]=['—','—']
            effects.append('|'.join(parts).replace('+nan','—').replace('nan','—'))
        results[sp]=res
    verdict=rule(results,safe)
    info=[f'# E{i} · {label(i)}','',verdict,'',
          '**[혼합 · 휴리스틱 포함]** [휴리스틱] 최초 성공 회차가 끝나면 행의 수집 정책에서 열의 후속 정책으로 전환한다. '+spec.expert(i),
          '',f'E{e} 모델 동결, 추가 학습 0. 학습 시드 {runs}, 평가 {cfg["eval_seed"]}, ID와 OOD 각 {n}과제, K{k} H{h}. 회차 간 전 이력 유지. '+('매회 예산 복원.' if safe else '비용과 위반 예산 없음.'),
          '', '전체 집계에 미발견도 포함한다. 후속 집계는 K−1회까지 발견한 과제에 한정한다. 다음 회차는 분기당 1회, 후속 전체는 남은 회차 수로 가중한다. 분기 수는 세 시드 합계다. —는 정의되지 않거나 표본이 없는 값이다.',
          '', '주대조는 후속 ASTEROID(A)−FM의 다음 성공률 격차를 A 수집과 다른 다섯 수집자 사이에서 비교한다. 두 수집자가 모두 발견한 과제만 짝짓고 시드와 수집자에 균등 가중한다. 양수면 A 수집에서 A의 상대 성적이 높다. 교집합에 시드별 0건 또는 쌍별 합계 30건 미만이 있으면 해당 비교는 보류한다. 시드별 0건은 균등 평균을 계산하지 않는다. 중립 4종은 A와 FM을 제외한 수집자다.',
          '', spec.NOTES.get(i,'개발 지도 재사용.')+' 시점과 경로, 수집 분포와 정답 추가 감독이 다르다. 과제 95% 구간은 대응 과제 4천 회 재표집이며 시드 변동과 다중 비교를 반영하지 않는다.',
          '',f'[전 회차](E{i}/episodes.md) · [시드별](E{i}/seeds.md) · [대응 대조](E{i}/contrasts.md) · [상호작용](E{i}/interactions.md) · [전체 수치](E{i}/summary.md)',
          '', 'W&B에서 config.donor 필터와 config.recipient 그룹을 사용한다. 분할별 episode, cumulative_return 및 비용이 있으면 mean_cost, cumulative_violation을 비교한다.','']
    for name,arr in [('episodes',episodes),('seeds',per),('contrasts',pairs),('interactions',effects),('summary',summary)]:
        (root/(name+'.md')).write_text('\n'.join(arr)+'\n')
    (root/'entries.json').write_text(json.dumps(meta,allow_nan=False))
    report(f'E{i}',info+effects+['']+matrices,verdict,paths,lambda:meta)
    return meta


def finish(i):
    from finalize import finalize
    entries=build(i)
    path=out(i)
    text='Read only. No commands. Critique the interpretation, safety and registered controls in Korean.\n'
    text+=spec.plan(i).read_text()+'\n'+(path/'draft.md').read_text()[:7700]
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],
                         input=text,capture_output=True,text=True,timeout=100)
        (ROOT/f'checks/E{i}-review.err').write_text(r.stderr+('' if r.returncode==0 else r.stdout))
        if r.returncode==0:
            (ROOT/f'checks/E{i}-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as exc:
        note('review unavailable',i,exc)
    for _ in range(9):
        if not any(pending(x) for x in entries):break
        time.sleep(4)
    finalize(f'E{i}',f'E{i}')


def watch(stream,studies):
    done=set()
    anchors={i:{} for i in studies}
    while True:
        outstanding=False
        batch=[]
        for i in studies:
            if not stream and (ROOT/f'reports/E{i}.md').is_file():continue
            try:
                for d,m,s in spec.cases(i):
                    if (i,d,m,s) in done:continue
                    if not all(cell(i,s,d,m,sp).is_file() for sp in SPLITS):continue
                    if stream:
                        values={sp:read(i,s,d,m,sp,anchors[i]) for sp in SPLITS}
                        job=entry(i,s,d,m,values)
                        if pending(job):
                            batch.append(job)
                            continue
                    done.add((i,d,m,s))
                if all((i,d,m,s) in done for d,m,s in spec.cases(i)):
                    if not stream:finish(i)
                else:outstanding=True
            except Exception:
                outstanding=True
                traceback.print_exc()
        if not outstanding:return
        if batch:
            try:publish(batch)
            except Exception:
                traceback.print_exc()
                time.sleep(30)
        else:time.sleep(12)


if __name__=='__main__':
    import sys
    stream='--stream' in sys.argv
    follow='--recheck' in sys.argv
    studies=[224,225,223] if follow else spec.old.BASES
    name='recheck' if follow else 'suite'
    if '--lake226' in sys.argv:studies,name=[226],'lake226'
    with (ROOT/'logs'/(name+('-stream.lock' if stream else '-report.lock'))).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch(stream,studies)
