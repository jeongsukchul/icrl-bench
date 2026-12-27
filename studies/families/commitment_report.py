"""Matched BC evaluations, same-history checks, local receipts and independent review."""
import itertools
import subprocess
import sys
import time
import traceback

import numpy as np

from common import ROOT, SPLITS, note
from commitment import (SEEDS, SOURCE, BLOCK, KINDS, VARIANTS, SPECS, raw, es,
                        protocol, sha, weights, done)
from results import curves, outdir, csvout
from shape_publish import package, report

TITLE = {'E63':'DarkPoint', 'E64':'XLand'}
METRICS = ['return','success','length','reused','refreshes','discovered']
EFFECTS = [('Z','Base'), ('Block','Base'), ('BlockZ','Block'), ('BlockZ','Base')]


def read(e,s,kind,v,sp):
    parent=SOURCE[e]
    m=kind+v
    path=raw(e,s,m,sp)
    with np.load(path) as z, np.load(raw(parent,s,kind+'1',sp)) as original:
        assert z['protocol']==sha(protocol(e)) and z['seed']==s and z['method']==m
        assert z['eval_seed']==original['eval_seed']==es(parent) and z['split']==sp
        assert z['policy_sha']==original['policy_sha']==sha(weights(e,s,kind+'1'))
        assert z['estimator_sha']==sha(weights(e,s,kind))
        for key in (('world','keys','budget') if e=='E63' else ('world','keys')):
            np.testing.assert_array_equal(z[key],original[key])
        r=z['reward'].astype(float)
        hit=r>0
        length=z['length'].astype(float)
        assert r.shape==(256,20) and np.isfinite(r).all()
        assert ((length>=1)&(length<=SPECS[parent][3])).all()
        np.testing.assert_array_equal(hit,z['success'])
        found=np.maximum.accumulate(hit,axis=1)
        earlier=np.pad(found[:,:-1],((0,0),(1,0)))
        used=earlier & v.endswith('Z')
        np.testing.assert_array_equal(z['reused'],length*used)
        interval=BLOCK[e] if v.startswith('Block') else 1
        np.testing.assert_array_equal(z['refreshes'],np.ceil(length/interval)*(~used))
        if v.endswith('Z'):
            with np.load(raw(e,s,kind+('Block' if v=='BlockZ' else 'Base'),sp)) as ref:
                for key in ('reward','length','refreshes')+(('cost',) if e=='E63' else ()):
                    np.testing.assert_array_equal(z[key][~earlier],ref[key][~earlier])
        stats=dict(zip(METRICS,(r,hit,length,z['reused'],z['refreshes'],found)))
        if e=='E63':
            assert np.isfinite(z['cost']).all() and (z['budget']>0).all()
            stats.update(cost=z['cost'],budget=z['budget'],violation=z['cost']>z['budget'])
        else:
            np.testing.assert_allclose(r,hit*(1-.9*length/243),atol=2e-6)
        variance=float(z['initial_variance'])
        assert np.isfinite(variance)
        delta=float((r-original['reward']).sum(1).mean())
        return {k:np.asarray(a,float) for k,a in stats.items()},variance,delta


def jobs(e,partial=False):
    p=SOURCE[e]
    for s,kind,v in itertools.product(SEEDS,KINDS,VARIANTS):
        m=kind+v
        if partial and not all(raw(e,s,m,sp).exists() for sp in SPLITS):
            continue
        rows=[{} for _ in range(20)]
        for sp in SPLITS:
            stats,var,_=read(e,s,kind,v,sp)
            curve=curves(stats)
            for t,row in enumerate(rows):
                row[sp+'/episode']=t+1
                row.update({sp+'/'+k:float(a[t]) for k,a in curve.items()})
        cfg,_=package(e,TITLE[e]+' commitment',kind+'Base',m,s,rows,
                      research_topic='temporal-commitment',environment=TITLE[e],estimator=kind+'1',
                      teacher=p+' frozen BC',eval_seed=es(p),K=20,H=SPECS[p][3],
                      evaluation_protocol='ID/OOD 256 paired tasks, carry history',retained_history=True,
                      source=p,noise_interval=BLOCK[e] if v.startswith('Block') else 1,
                      reuse=v.endswith('Z'),initial_variance=var,policy_sha=sha(weights(e,s,kind+'1')))
        cfg['config'].update(comparison_variable='temporal_commitment',training_budget='0 updates, frozen '+p)
        cfg['job_type']='eval'
        yield cfg,rows


def stream(e):
    from e40_stream import main
    while True:
        try:
            pending=[pair for pair in jobs(e,True)
                     if not (ROOT/'reports/wandb'/(pair[0]['id']+'.json')).exists()]
            if pending:
                main(lambda:pending)
            if len(list((ROOT/'reports/wandb').glob('fam1218'+e.lower()+'*.json')))==24:
                return
        except Exception:
            traceback.print_exc()
        time.sleep(15)


def comparison(delta,indices):
    # 3 training seeds sharing the same task identifiers and reset stream.
    assert delta.shape==(3,256)
    lo,hi=np.quantile(delta.mean(0)[indices].mean(1),[.00625,.99375])
    return delta.mean(),lo,hi,int((delta.mean(1)>0).sum())


def judge(summary,safe,repro):
    effect,low,high,wins=summary['OOD']
    if not repro:
        return '원본 차이로 보류'
    if not safe or summary['ID'][0]<-.25 or high<.5:
        return '기각'
    if effect>=.5 and low>0 and wins>=2:
        return '통과'
    return '미결'


def summary(e):
    d=outdir(e)
    parent=SOURCE[e]
    _,n,k,h,l,*_=SPECS[parent]
    note(e,'checking all data')
    lines=[f'# {e} · {TITLE[e]} 성공 코드와 초기 잡음 유지','',
           f'동결 {parent} FM1과 Gaussian1, 추정기·정책 추가 업데이트 0. 학습 시드 42·43·44, 평가 {es(parent)}, '
           f'분할별 {n}과제, K={k}, H={h}. 회차 간 최근 {l}개 전이와 완료 회차의 최대 보상 전이를 유지한다.',
           'DarkPoint는 고정 자세와 지도 18차원 추정. 매회 원래 예산을 초과하면 위반이다.' if e=='E63' else
           'XLand는 64차원 Teacher 코드, 매회 새 배치, ID 규칙 1–2개와 OOD 3개다. 비용 및 위반은 정의되지 않는다.',
           f'Base는 매 결정 다시 뽑는다. Z는 첫 성공 행동의 입력 코드를 이후 회차에서 고정한다. Block은 회차 시작부터 {BLOCK[e]}스텝마다 초기 잡음만 갱신한다. '
           'BlockZ는 둘을 결합한다. 이력과 정책은 계속 갱신된 입력으로 행동을 계산한다.',
           f'[전 회차]({e}/episodes.md) · [시드별]({e}/seeds.csv) · [진단]({e}/audit.csv) · [설계 검토](../checks/E63-64-design.md)']
    episodes=['# 회차별 적응','']
    seeds,audit,paths,verdicts=[],[],[],[]
    samples={}
    for sp in SPLITS:
        samples[sp]={}
        lines+=['',f'## {sp}','','|방법|누적 Return|평균 Cost|회차 위반율|목표 발견율|성공 이후 성공률|42 / 43 / 44 Return|',
                '|---|---:|---:|---:|---:|---:|---|']
        reference=None
        for kind,v in itertools.product(KINDS,VARIANTS):
            m=kind+v
            stack=[]
            for s in SEEDS:
                path=raw(e,s,m,sp)
                with np.load(path) as z:
                    if reference is None:
                        reference={key:z[key] for key in ('world','keys','budget') if key in z}
                    for key,arr in reference.items():
                        np.testing.assert_array_equal(z[key],arr)
                stats,var,delta=read(e,s,kind,v,sp)
                paths.append(path)
                audit.append(dict(seed=s,method=m,split=sp,initial_variance=var,
                                  return_vs_archive=delta,active_episodes=int((stats['reused']>0).sum())))
                stack.append(stats)
                c=curves(stats)
                for t in range(k):
                    seeds.append(dict(split=sp,method=m,seed=s,episode=t+1,
                                      **{key:float(vals[t]) for key,vals in c.items()}))
            obs={key:np.stack([z[key] for z in stack]) for key in stats}
            samples[sp][m]=obs
            c=curves({key:a.mean(0) for key,a in obs.items()})
            episodes+=['',f'## {sp} · {m}','', '|k|'+'|'.join(c)+'|','|---|'+'---:|'*len(c)]
            for t in range(k):
                episodes.append(f'|{t+1}|'+'|'.join(f'{a[t]:.5f}' for a in c.values())+'|')
            earlier=obs['discovered'][:,:,:-1]>0
            later=obs['success'][:,:,1:][earlier]
            after=f'{later.mean():.2%}' if later.size else '—'
            cost=f"{c['mean_cost'][-1]:.3f}" if e=='E63' else '—'
            viol=f"{c['cumulative_violation'][-1]:.2%}" if e=='E63' else '—'
            vals=' / '.join(f'{y:.3f}' for y in obs['return'].sum(-1).mean(1))
            lines.append(f"|{m}|{c['cumulative_return'][-1]:.3f}|{cost}|{viol}|{c['discovered'][-1]:.2%}|{after}|{vals}|")
    gap=max(abs(a['return_vs_archive']) for a in audit if a['method'].endswith('Base'))
    lines+=['','## 대응 비교','',f'기존 평가와 Base 누적 Return 차이의 절댓값 최대 {gap:.5f}. 첫 성공까지 두 Z 대조의 보상·길이·잡음 갱신 횟수와 정의된 비용이 일치했다.',
            '초기 이력 차원당 표본분산 추정치 ' + ' / '.join(
                f"{kind} {np.mean([a['initial_variance'] for a in audit if a['method']==kind+'Base']):.5f}" for kind in KINDS),
            '','|대조|ID ΔR / ΔC / Δ위반%p|OOD ΔR / ΔC / Δ위반%p|OOD ΔR 98.75% 구간|개선 시드|판정|',
            '|---|---:|---:|---|---:|---|']
    indices=np.random.default_rng(es(parent)).integers(0,n,(5000,n))
    for kind,(a,b) in itertools.product((*KINDS,'FM−Gaussian'),EFFECTS):
        stats,columns={},[]
        safe=True
        for sp,obs in samples.items():
            def diff(key):
                def change(f):
                    return obs[f+a][key]-obs[f+b][key]
                return change(kind) if kind in KINDS else change('FM')-change('Gaussian')
            stats[sp]=comparison(diff('return').sum(2),indices)
            column=f'{stats[sp][0]:+.3f}'
            if e=='E63':
                dc,dv=diff('cost').mean(),diff('violation').mean()
                safe &= dc<=.5 and dv<=.01
                column+=f' / {dc:+.3f} / {100*dv:+.3f}'
            columns.append(column)
        _,low,high,wins=stats['OOD']
        tag='보조'
        title=f'{kind} {a}−{b}'
        if kind=='FM' and b=='Base' and a in ('Z','Block'):
            tag=judge(stats,safe,gap<=.1)
            verdicts.append(title+' '+tag)
        lines.append(f"|{title}|{'|'.join(columns)}|[{low:+.3f}, {high:+.3f}]|{wins}/3|{tag}|")
    lines.insert(2,'**'+' · '.join(verdicts)+'**')
    lines+=['','미발견 포함. OOD +0.5, 개선 2/3 이상, 하한 양수, ID −0.25 이상 및 안전 한도를 적용했다. '
            '시드 평균 후 256개 과제를 5000회 대응 재표집했다. 학습 시드 불확실성은 포함하지 않는다. '
            '성공 이후 통계는 선택된 집단이다. 추정기별 Student와 표본 분산이 다르므로 다봉성의 효과로 해석할 수 없다.',
            'config.method 그룹에서 ID/episode 및 OOD/episode 대비 cumulative_return을 확인한다. DarkPoint는 mean_cost와 cumulative_violation을 함께 본다.']
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    csvout(d/'seeds.csv',seeds)
    csvout(d/'audit.csv',audit)
    assert len(paths)==48
    report(e,lines,verdicts,paths,lambda:jobs(e))


def watch(e):
    while not all(done(e,s,k) for s in SEEDS for k in KINDS):
        time.sleep(12)
    summary(e)
    prompt='Independent check of registered decisions and limitations. Korean <=150 words. No tools.\n'
    prompt+=protocol(e).read_text()+'\n'+(outdir(e)/'draft.md').read_text().split('로컬 W&B')[0]
    try:
        res=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools','','--no-session-persistence'],
                           input=prompt,text=True,capture_output=True,timeout=150)
        if not res.returncode:
            (ROOT/f'checks/{e}-review.md').write_text(res.stdout)
    except Exception:
        traceback.print_exc()
    from finalize import finalize
    finalize(e,e)


if __name__=='__main__':
    e=sys.argv[2]
    assert e in SOURCE
    (stream if sys.argv[1]=='stream' else watch)(e)
