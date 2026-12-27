"""E41 numerical checks, paired comparisons, report and W&B series."""
import csv
import hashlib
import json
import sys
from functools import lru_cache
import numpy as np
from e40_data import RULES, posterior, counts
from e41_data import NEW, ES, DRAWS, SEEDS, BASE, METHODS, EST, benchmarks, replay
from results import ROOT, LINK, rid, outdir, write

D = outdir('E41')
SPLITS = ('ID','OOD')
SETS = ('Dev','New')


def score(a,p):
    optimal = p>.5
    ok = a==optimal[:,None]
    paired = (ok[::2]&ok[1::2]).mean()
    success = np.where(a,p[:,None],1-p[:,None]).mean()
    return dict(success=success,paired=paired,optimal=ok.mean())


@lru_cache(None)
def verify(seed):
    with np.load(ROOT/f'raw/E41-{seed}.npz') as f:
        raw = dict(f)
    assert int(raw['seed'])==seed and int(raw['eval_seed'])==NEW
    assert all(np.isfinite(v).all() for v in raw.values())
    test,r = benchmarks()
    assert np.array_equal(raw['test'],test) and np.array_equal(raw['rule'],r)
    assert np.array_equal(raw['goal'],replay(seed)[-1])
    # Recompute posteriors by multiplying failure likelihoods for each actual visit.
    w = np.ones((len(r),16))
    w[r>0,:4] = 3
    w[r>0,8:12] = 3
    for col in test[0].T:
        w[np.arange(len(r)),col] *= np.where(r==2,.4,0)
    w /= w.sum(1,keepdims=True)
    for order in test:
        np.testing.assert_allclose(w,posterior(order,r))
    p = w[:,8:].sum(1)
    np.testing.assert_allclose(p[::2]+p[1::2],1)
    assert np.all(raw['Exact']==(p>.5)[None,:,None])
    cnt = (counts(test[0])==0).reshape(len(r),2,8).sum(-1)
    assert np.all(raw['Count']==(cnt[:,1]>cnt[:,0])[None,:,None])
    with np.load(ROOT/f'raw/E40-{seed}.npz') as old:
        for name in BASE[3:]:
            assert np.array_equal(raw[name][:,:768,0],old[name]>0)
    stats = {}
    for name in METHODS:
        a = raw[name]
        assert a.shape[:2]==(2,len(r)) and a.shape[2] in (1,DRAWS) and a.dtype==bool
        if name not in BASE:
            assert raw[name+'_loss'].shape==(600,)
            assert (ROOT/f'models/E41/s{seed}/{name}.msgpack').stat().st_size>100
        if name+'_pre' in raw:
            assert raw[name+'_pre'].shape==(1000,)
        for i,sp in enumerate(SPLITS):
            for s,subset in enumerate(SETS):
                for j,rule in enumerate(RULES):
                    mask = ((np.arange(len(r))>=768)==s)&(r==j)
                    val = score(a[i,mask],p[mask])
                    if name+'_flip' in raw:
                        flips = raw[name+'_flip'][i,mask]
                        val['change'] = (flips!=a[i,mask]).mean()
                        val['flipped_paired'] = score(flips,p[mask])['paired']
                    if name+'_cells' in raw:
                        cells = raw[name+'_cells'][i,mask]
                        assert cells.max()<16 and cells.shape[1]==DRAWS
                        freq = np.eye(16)[cells].mean(1)
                        val['cell_tv'] = .5*np.abs(freq-w[mask]).sum(1).mean()
                        val['unsupported'] = (freq*(w[mask]==0)).sum(1).mean()
                    stats[name,subset,sp,rule] = val
    return raw,stats


def jobs41(seeds=SEEDS):
    for seed in seeds:
        raw,stats = verify(seed)
        for name in METHODS:
            rows=[]
            if name+'_pre' in raw:
                for i,v in enumerate(raw[name+'_pre'].reshape(20,50).mean(1)):
                    rows.append({'pretrain/updates':(i+1)*50,'pretrain/loss':float(v)})
            if name+'_loss' in raw:
                for i,v in enumerate(raw[name+'_loss'].reshape(12,50).mean(1)):
                    rows.append({'train/updates':(i+1)*50,'train/bc':float(v)})
            row = {}
            for sub in SETS:
                for sp in SPLITS:
                    prefix = ('' if sub=='New' else 'Dev_')+sp
                    for rule in RULES:
                        for k,v in stats[name,sub,sp,rule].items():
                            row[f'{prefix}/{rule}_{k}']=float(v)
            rows.append(row)
            cfg=dict(experiment_id='E41',comparison_suite='family-1218-E41',comparison_variable='method',
                     baseline='History',method=name,task='Two-region',attempt=1,seed=seed,
                     eval_seed=NEW,development_seed=ES,history_length=8,pairs_per_rule=64,
                     draws=raw[name].shape[2],batch=128,policy_updates=600 if name not in BASE else 0,
                     representation='raw' if name.startswith('Raw') else ('z' if name.startswith('Z') else 'control'),
                     pretrain_updates=1000 if name+'_pre' in raw else 0,
                     source='E40' if name in BASE else 'E41',training_budget='E40 offline replay, no new transitions',
                     data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
            yield dict(id=rid('E41',name,seed),name=f'E41 · {name} · s{seed}',job_type='diagnostic',
                       group='E41 · Two-region estimators',config=cfg,
                       tags=['family-1218','icrl-comparison','E41','two-region',name]),rows


def collect():
    data = [verify(seed)[1] for seed in SEEDS]
    def vec(m,sp='OOD',rule='Repeat',metric='paired',subset='New'):
        return 100*np.array([s[m,subset,sp,rule][metric] for s in data])
    main = 'ZFMMean'
    controls = ['History','ZGMM4Mean']
    deltas = [vec(main)-vec(c) for c in controls]
    safety = [(vec(main,rule='Weighted',metric='success')-vec(c,rule='Weighted',metric='success')).mean() for c in controls]
    verdict='미결'
    if all(d.mean()>=5 and d.min()>0 for d in deltas) and min(safety)>=-.5:
        verdict='추가 검증 후보'
    elif any(d.max()<=0 for d in deltas):
        verdict='이 설정에서 ZFMMean 우위 기각'
    with (D/'by_seed.csv').open('w') as f:
        fields = ['success','optimal','paired','change','flipped_paired','cell_tv','unsupported']
        w = csv.writer(f)
        w.writerow(['seed','method','set','split','rule',*fields])
        for seed,s in zip(SEEDS,data):
            for k,v in s.items():
                w.writerow([seed,*k,*[v.get(a,'') for a in fields]])
    lines = [f'# E41 · 두 구역 단일 선택 · {verdict}','',
        '주 지표는 새 반복 방문 OOD에서 대칭인 두 이력 모두에 최적의 선택을 한 쌍의 비율이다. 성공 확률은 선택한 구역의 사후질량이다. 같은 선택이라도 반복 조건에서 최적이면 51.300%, 반대면 48.700%다. 두 지표의 단위는 %다.',
        '', '|ZFMMean 대비 기준|42 차이|43 차이|44 차이|평균 차이|가중 OOD 성공 차이|',
        '|---|---:|---:|---:|---:|---:|']
    for c,d,g in zip(controls,deltas,safety):
        lines.append(f'|{c}|'+''.join(f'{a:+.3f}|' for a in [*d,d.mean(),g]))
    lines += ['','차이는 ZFMMean에서 기준을 뺀 %p다. 두 기준 각각 평균 +5%p, 세 시드 모두 양수, 가중 OOD 성공률 하락 0.5%p 이내가 재검증 기준이다. 어느 한 기준에서 세 시드 모두 0 이하이면 기각한다. 나머지는 미결이다.',
        '', '평가 시드 2026122441, 규칙당 64쌍, ID와 방문 순서를 구역별로 묶은 OOD 각각 384개 이력이다. 훈련 및 E40 평가의 방문 횟수 벡터를 제외했다. 아래 개발 표는 2026122440, 규칙당 128쌍, 분할별 768개 이력을 재사용했다. 같은 자료의 순서만 바꾼 두 분할이다. 8회 실패 후 한 번 선택한다. 시드 42·43·44를 동일 가중했다. 비용과 누적 주행은 정의하지 않았다.',
        '', '## 방법',
        '', 'Clock은 좌측, Count는 미방문 수, Exact는 최적 수식이다. History, VAE, Swap과 정확한 사후확률 토큰 Posterior는 E40 정책이다. PosteriorDraw는 사후분포 표본 하나를 준다. Memory는 위치별 방문 횟수, Random은 학습 전 인코더, RewardAE는 결정론적 보상 복원기, ZMLP는 이력을 펼친 MLP다.',
        '', 'Raw는 16칸 one-hot, Z는 8차원 고정 코드다. 목표를 관측할 수 있는 학습 시점에만 실제 칸을 정답으로 사용한다. Point는 MSE, Gaussian은 대각 공분산, GMM4는 4성분, FM은 Euler 16, CrossFM은 매 적분 시점에 이력 토큰을 참조한다. Categorical은 칸별 확률이다. Mean은 16개 표본의 평균 한 개, Moment는 16개로 계산한 전체 공분산 Gaussian 표본, Projected와 Compatible은 각각 전체 및 관측과 양립하는 칸으로 투영한다. 단일 표본 정책은 32회 반복을 평균했다. 모든 조건의 행동 결정에 동일한 이력 Transformer 구조를 쓴다.',
        '', 'G/F는 Gaussian/FM이다. Align은 목표 정렬, NCE는 대조 학습, Obs는 방문 횟수 복원, Mem은 방문 횟수 입력, Both는 Obs와 Mem의 결합이다. 위험 정보나 회차 전환은 이 과제에 없다. 추정기를 추가 학습하는 조건은 1000 업데이트, BC는 E40과 같이 600 업데이트다.',
        '', '[등록 원문](E41/registered.md) · [시드별 전체 결과](E41/by_seed.csv) · [학습 추이](E41/training.csv) · [설계 검토](../checks/E41-design.md) · [로컬 W&B]('+LINK+') · [방법별 직접 링크](E41/links.md)']
    for sub in ('New','Dev'):
        title = '새 평가' if sub=='New' else 'E40 개발 평가'
        lines += ['', f'## {title}', '', '각 칸은 성공 확률 / 좌우 모두 최적인 쌍의 비율이다.',
                 '', '|방법|ID 균일|ID 가중|ID 반복|OOD 균일|OOD 가중|OOD 반복|','|---|---:|---:|---:|---:|---:|---:|']
        for m in METHODS:
            row = []
            for sp in SPLITS:
                for rule in RULES:
                    values = [vec(m,sp,rule,k,sub).mean() for k in ('success','paired')]
                    row.append('%.3f / %.2f'%tuple(values))
            lines.append('|'+m+'|'+'|'.join(row)+'|')
    lines += ['', '## 새 반복 OOD의 토큰 교환과 표본 진단','',
              '반대편 이력의 토큰을 넣었을 때 결정이 바뀐 비율과 교환 후 쌍 최적률이다. TV는 최근접 목표로 읽은 32표본과 이론적 사후분포의 총변동거리다. 표본 유한성에 따른 오차가 포함된다. 기초 추정기의 원표본에만 표기한다. Point는 같은 점을 반복한다.','',
              '|방법|선택 변경 %|교환 후 쌍 %|TV|','|---|---:|---:|---:|']
    for m in METHODS[3:]:
        vals=[s[m,'New','OOD','Repeat'] for s in data]
        tv = f"{np.mean([v['cell_tv'] for v in vals]):.4f}" if 'cell_tv' in vals[0] else '—'
        lines.append(f"|{m}|{vec(m,metric='change').mean():.2f}|{vec(m,metric='flipped_paired').mean():.2f}|{tv}|")
    with (D/'training.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['method','seed','stage','updates','mean_loss_last_50'])
        for meta,rows in jobs41():
            for row in rows[:-1]:
                w.writerow([meta['config']['method'],meta['config']['seed'],next(iter(row)).split('/')[0],*row.values()])
    links=['# E41 · 로컬 W&B','',f'[프로젝트]({LINK})에서 config.experiment_id=E41, diagnostic 필터. config.method로 그룹화하고 OOD/Repeat_paired, ID/Repeat_success, OOD/Repeat_change를 본다. train/updates와 train/bc, pretrain/updates와 pretrain/loss를 쓴다. Mean 등은 같은 기초 추정기 학습을 공유한다.','']
    for m in METHODS:
        links.append('- '+m+' '+' '.join(f'[s{s}]({LINK}/runs/{rid("E41",m,s)})' for s in SEEDS))
    (D/'links.md').write_text('\n'.join(links)+'\n')
    (D/'draft.md').write_text('\n'.join(lines)+'\n')
    hashes = {f'E41-{s}.npz':hashlib.sha256((ROOT/f'raw/E41-{s}.npz').read_bytes()).hexdigest() for s in SEEDS}
    write(D/'check.json',verdict=verdict,runs=len(METHODS)*3,sha256=hashes)
    print('\n'.join(lines[:8]))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect()
    elif sys.argv[1]=='upload':
        from e40_stream import main
        subset = tuple(map(int,sys.argv[2:])) or SEEDS
        main(lambda:jobs41(subset))
