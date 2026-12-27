"""Paired comparison with the original, frozen evaluation arrays."""
import sys
from functools import lru_cache
import numpy as np
from feedback_spec import *
from control_report import contrast,decision
from commit_report import metrics
from results import curves,csvout
from shape_publish import package,report

@lru_cache(maxsize=144)
def load(i,s,m,sp):
    e=ENV[i]
    f=path(i,s,m,sp)
    if m in REUSE:
        hashes=json.loads((out(PARENTS[i])/'check.json').read_text())['sha256']
        assert hashes[f.name]==digest(f)
    with np.load(f) as data:
        d=dict(data)
    if m not in REUSE:
        assert str(d['protocol'])==digest(SPEC)
        assert str(d['method'])==m
    assert (int(d['seed']),str(d['split']),int(d['eval_seed']))==(s,sp,eval_seed(e))
    n,k,h=TASKS[e][1:4]
    assert d['reward'].shape==d['length'].shape==d['success'].shape==(n,k)
    assert np.isin(d['success'],[0,1]).all()
    assert ((d['length']>=1)&(d['length']<=h)).all()
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind in 'fc')
    if e in (80,81):
        assert d['cost'].shape==(n,k) and d['budget'].shape==(n,) and (d['cost']>=0).all()
    if e==82:np.testing.assert_allclose(d['reward'],d['success']*(1-.9*d['length']/h),atol=2e-6)
    if m!='DPTFull' or s!=42:
        ref=load(i,42,'DPTFull',sp)
        for col in ('world','keys','starts','order','budget'):
            assert (col in d)==(col in ref)
            if col in ref:np.testing.assert_array_equal(d[col],ref[col])
    return d


def training(i,s,m):
    f=trainfile(i,s,m)
    d=json.loads(f.read_text())
    assert d['shared']==digest(modeldir(PARENTS[i],s)/'shared2000.msgpack')
    assert d['sha']==digest(f.with_suffix('.msgpack')) and d['protocol']==digest(SPEC)
    assert (d['seed'],d['method'])==(s,m)
    assert [r['train/updates'] for r in d['rows']]==list(range(2100,4001,100))
    assert d['steps']>0 and d['expert_steps']>0
    assert all(np.isfinite(list(r.values())).all() for r in d['rows'])
    return d


def jobs(i,partial=False):
    if partial and not (ROOT/f"reports/E{PARENTS[i]}.md").exists():return
    e=ENV[i]
    title,n,k,h,*_=TASKS[e]
    exp=f'E{i}'
    for s in SEEDS:
        for job,names in [('eval',METHODS),('train',NEW)]:
            for m in names:
                if job=='train':
                    if partial and not trainfile(i,s,m).exists():continue
                    rows=training(i,s,m)['rows']
                else:
                    if partial and not all(path(i,s,m,sp).exists() for sp in SPLITS):continue
                    rows=[{} for _ in range(k)]
                    for sp in SPLITS:
                        c=curves(metrics(load(i,s,m,sp)))
                        for t,row in enumerate(rows):
                            row[sp+'/episode']=t+1
                            row.update({sp+'/'+key:float(v[t]) for key,v in c.items()})
                meta,_=package(exp,title+' estimated feedback','AdaptFM',m,s,rows,
                      eval_seed=eval_seed(e),K=k,H=2 if e==90 else h,trials_per_split=n,retained_history=True,
                      required_baselines=['DPT','ASTEROID'],environment=title,protocol_sha=digest(SPEC),
                      evaluation_protocol=SPEC.name,source=path(i,s,m,'ID').name.split('-')[0],
                      context_length=k*h,estimated_actor_input=m.startswith('Est'))
                meta['job_type']=job
                if job=='train':meta['id']+='train'
                meta['tags'].extend(['estimated-feedback','paired'])
                meta['config'].update(comparison_suite='Estimate-'+exp,comparison_variable='rollout_training_code',
                    training_budget='archived evaluation' if m in REUSE else 'shared 2000 + 2000 x 64, own 32',
                    updates=4000 if job=='train' else 0)
                yield meta,rows


def upload(i):
    from e40_stream import main
    main(lambda:((meta,rows) for meta,rows in jobs(i,True)
                 if not (ROOT/'reports/wandb'/(meta['id']+'.json')).exists()))


def extra(i,paths):
    lines=['# 실행과 재현 검사','',f'[기존 훈련량](../E{PARENTS[i]}/training.md) · [원 정책](../E{ENV[i]}/training.md)',
           '고정 추정기. 각 분기는 2,000회 Adam 상태에서 추가로 2,000×64, 시연과 자체 방문 행을 32개씩 사용했다. 각 Visit과 Est는 동일 수집을 공유하므로 수집량은 한 번만 합산한다. 수집 시간에는 컴파일이 포함될 수 있다.',
           '','|시드|분기|파라미터|시연|자체 방문 및 전문가 라벨|수집 초|학습 초|마지막 손실|BC 재현 최대 차이|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    sens=['# 조건부 행동 차이','',
        '같은 훈련 방문 이력의 회차 시작에서 독립 표본 2개를 만들고 중간 시점의 같은 공개 관측에서 제어기만 바꾼다. 에너지는 연속 행동 또는 이산 행동 확률 벡터의 제곱 거리 평균이다. 이산 행동은 최빈 행동 변경률도 기록한다. Point의 두 출력은 항상 같다. 훈련 상태에서의 민감도로 해석한다. E69의 Teacher 기준 유지율과 직접 비교하지 않는다.',
        '','|시드|방법|기존 에너지|새 에너지|비율|기존 변경 %|새 변경 %|회차별 추정 코드 MSE|','|---|---|---:|---:|---:|---:|---:|---|']
    replay=['','## BC 가중치 재현 오차가 큰 시드의 보조 재학습','',
        '기존 Adapt와 별개로 같은 실행에서 원래 정답 입력 수집과 2,000회 학습을 재현했다. 원판정은 보관된 원 비교군을 유지한다. 재현 대상이 없으면 표는 비어 있다.',
        '','|시드|분할|방법|추가 수집량|누적 Return|평균 Cost|회차 위반 %|','|---|---|---|---:|---:|---:|---:|']
    aux=[]
    for s in SEEDS:
        for m in NEW:
            d=training(i,s,m)
            kind=m.removeprefix('Est').removeprefix('Visit')
            src=modeldir(i,s)/(kind+'-proposals.npz')
            assert d['proposal_sha']==digest(src)
            with np.load(src) as z:
                assert z['counts'].sum()==d['steps'] and np.isfinite(z['z']).all()
                err=((z['z']-z['truth'][:,None])**2).mean((0,2))
            old,new=d['base'],d['probe']
            ratio='—' if old['energy']==0 else f"{new['energy']/old['energy']:.4f}"
            flip=lambda v:'—' if v is None else f'{100*v:.2f}'
            sens.append(f"|{s}|{m}|{old['energy']:.6g}|{new['energy']:.6g}|{ratio}|{flip(old['flip'])}|{flip(new['flip'])}|"+', '.join(f'{v:.5g}' for v in err)+'|')
            lines.append(f"|{s}|{m}|{d['parameters']}|{d['expert_steps']}|{d['steps']}|{d['collection_seconds']:.2f}|{d['elapsed']:.2f}|{d['rows'][-1]['train/loss']:.6g}|{d['bc_error']:.6g}|")
        if d.get('demo_delta'):
            aux.append(f"- **재현 불일치** s{s} 시연 행 차이 {d['demo_delta']:+d}, 첫 100회 손실 차이 {d['first_loss_diff']:.6g}. 원판정은 산술값만 보존한다. 동일 실행 비교를 참고하며 독립 재현 전 해석 보류.")
        if d['bc_error']>=2.e-5 or d.get('demo_delta'):
            record=json.loads(trainfile(i,s,'ReplayFM').read_text())
            assert digest(trainfile(i,s,'ReplayFM').with_suffix('.msgpack'))==record['sha']
            for sp in SPLITS:
                paths.add(path(i,s,'ReplayFM',sp))
                for m in ('AdaptFM','ReplayFM','EstFM'):
                    c=curves(metrics(load(i,s,m,sp)))
                    vals='|'.join(f'{c[k][-1]:.5f}' if k in c else '—' for k in ('cumulative_return','mean_cost','cumulative_violation'))
                    replay.append(f"|{s}|{sp}|{m}|{record['steps'] if m=='ReplayFM' else '—'}|{vals}|")
            r=lambda m:load(i,s,m,'OOD')['reward'].sum(1).mean()
            aux.append(f"- s{s} EstFM − 원 AdaptFM {r('EstFM')-r('AdaptFM'):+.4f}, EstFM − 재학습 AdaptFM {r('EstFM')-r('ReplayFM'):+.4f}")
    (out(i)/'sensitivity.md').write_text('\n'.join(sens)+'\n')
    (out(i)/'training.md').write_text('\n'.join(lines+replay)+'\n')
    return aux


def build(i):
    from control_report import episode_tables
    guard(i)
    e=ENV[i]
    title,n,k,h,*_,threshold=TASKS[e]
    d=out(i)
    ex=f'E{i}'
    lines=[f'# {ex} · {title} 추정 코드 자기 이력 증류','',
           f'학습 42·43·44, 평가 {eval_seed(e)}, ID 및 OOD 각 {n}과제, K={k}, H={2 if e==90 else h}. 회차 간 완료 전이 이력 유지.',
           '평균 Cost와 회차 위반율은 매회 예산을 복원해 산출했다.' if e in (80,81) else '이 과제에는 Cost와 위반 예산이 없다.',
           f'[회차별·시드별 결과]({ex}/episodes.md) · [대응 차이와 구간]({ex}/paired.csv) · [학습·재현]({ex}/training.md) · [행동 민감도]({ex}/sensitivity.md) · [원 실험](E{PARENTS[i]}.md) · [변경 기록]({ex}/checks.md) · [설계 검토](../checks/E102-112-design.md)']
    table,episodes,scores,paths=episode_tables(i,k,lines,METHODS,path,load)
    aux=extra(i,paths)
    pairs=[(a+kind,b+kind) for kind in ('FM','Gaussian','Point') for a,b in
           (('Est','Adapt'),('Visit','Adapt'),('Est','Visit'))]
    pairs+=[(a,b) for a in NEW for b in ('DPTFull','ASTEROIDFull','FM1Full','FMStudent')]
    pairs+=[(a+'FM',a+b) for a in BRANCHES for b in ('Gaussian','Point')]
    draws=np.random.default_rng(eval_seed(e)).integers(n,size=(2000,n))
    records=[]
    for a,b in pairs:
        rows=contrast(i,scores,a,b,draws)
        records+=rows
        r=next(v for v in rows if v['split']=='OOD' and v['metric']=='return')
        if (a,b)==pairs[0]:
            verdict=decision(rows,threshold)
            lines+=['',f"**원판정 {verdict}** · EstFM − AdaptFM · OOD Δ누적 Return {r['delta']:+.4f} [95% {r['lower']:+.4f}, {r['upper']:+.4f}], 양수 {r['wins']}/3, 문턱 {threshold}.",
                    '시드별 ΔReturn '+', '.join(f"{s} {r[f's{s}']:+.4f}" for s in SEEDS)+'.']
            for sp in SPLITS:
                lines.append('- '+sp+' '+' · '.join(f"Δ{v['metric']} {v['delta']:+.4f}" for v in rows if v['split']==sp))
            lines+=['','|보조 대조|분할|Δ누적 Return|Δ평균 Cost|Δ회차 위반 %p|Δ평균 성공 %p|','|---|---|---:|---:|---:|---:|']
        elif (a,b) in pairs[1:9] or (a=='EstFM' and b in ('DPTFull','ASTEROIDFull','EstPoint','EstGaussian')):
            for sp in SPLITS:
                values={row['metric']:row['delta'] for row in rows if row['split']==sp}
                lines.append(f'|{a} − {b}|{sp}|'+
                    '|'.join(f'{values[name]:+.4f}' if name in values else '—' for name in ('return','cost','violation','success'))+'|')
    lines+=['','Adapt는 정답 또는 시연 명령을 사용해 수집했다. Visit과 Est는 추정값을 받아 같은 상태를 방문하며 정답 전문가의 행동을 학습한다. Visit은 학습 입력만 정답으로 치환하고 Est는 방문에 쓴 추정값을 그대로 학습한다. 추가 2,000회 중 매 배치의 절반은 기존 시연이다.',
            '추정기별 별도 제어기다. 기존 12개 방법은 동일 평가 배열 재사용. 주대조는 시스템 효과다. 회차마다 표본 하나를 유지했다. 훈련 초반 이력에서 측정한 행동 민감도는 다봉성이나 일반화의 증거가 아니다.',
            '시드 평균 후 같은 과제를 짝지어 2,000회 재표집했다. 시드 불확실성·다중 비교를 반영하지 않은 개발 과제 결과다. 모든 보조 대조의 시드별 수치와 구간은 paired.csv에 있다.']
    if e==89:lines.append('Push는 과거 명령 시연과 실제 목표 라벨이 충돌할 수 있다. Visit − Adapt에는 라벨 변경도 포함된다.')
    if e==90:lines.append('Alchemy는 같은 규칙의 순서를 바꾼 OOD다. 한 결정과 자동 제출이 한 회차로 FM1Full과 FMStudent는 같다.')
    if aux:lines+=['','BC 재현 오차가 큰 시드에서 원 대조군과 재학습 대조군의 OOD 차이를 비교했다. 방향이 바뀌면 해석을 유보한다.',*aux]
    lines+=table+['',f'로컬 W&B에서 comparison_suite=Estimate-{ex}, job_type=eval, config.method로 그룹화한다. ID/episode 및 OOD/episode에 cumulative_return, mean_cost, cumulative_violation, mean_success를 표시한다. 학습은 train/updates와 train/loss를 본다.']
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    csvout(d/'paired.csv',records)
    assert len(list(jobs(i)))==72
    report(ex,lines,verdict,sorted(paths),lambda:jobs(i))


if __name__=='__main__':
    build(int(sys.argv[1]))
