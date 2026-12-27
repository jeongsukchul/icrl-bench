"""Crossed, paired analysis. A history source owns all its rollout outcomes."""
from evidence import HERE,ROOT,METHODS,SPLITS,sha,write,save_csv,require
from decisions import energy_rule,WAIT
import numpy as np

FIELDS=('energy','mean_mse','corrected_mean_mse','sample_mse','variance','coverage90','width90','clip_rate','action_mse')
GM=('entropy','effective_components','max_weight','max_responsibility','top_mse','best_mse','weighted_component_mse','selected_mse')


def load_cell(seed,sp):
    d=ROOT/'matched'/str(seed)
    source=ROOT/'out'/f'inference_{seed}'/(sp+'.npz')
    path=d/f'scores_{sp}.npz'
    trace=d/f'trace_{sp}.npz'
    if not path.is_file() or not trace.is_file():
        return None
    with np.load(trace) as t:
        require(t['original']==sha(source) and t['capture']==sha(HERE/'e07/capture.py') and
                t['replay']==sha(HERE/'e07/replay.py'),trace)
    with np.load(path) as a, np.load(source) as orig:
        require((int(a['seed']),str(a['split']),int(a['eval_seed']),int(a['draws']))==(seed,sp,2026121911,64),path)
        require(a['original']==sha(source) and a['trace_sha']==sha(trace) and a['source']==sha(HERE/'e07/probe.py'),path)
        require(tuple(a['names'])==METHODS and a['checks'].shape==(4,2),path)
        require((a['checks']<=np.array([.001,.01])).all(),path)
        out={k:a[k].astype(float) for k in FIELDS+GM+('weight','responsibility','component_mse','component_std','selected')}
        for k,y in out.items():
            require(np.isfinite(y).all() and (y.shape==(4,4,256,20) if k in FIELDS else y.shape[:3]==(4,256,20)),k)
        for name in ('component_mu','component_sd'):
            y=a[name].astype(float)
            require(y.shape==(4,256,20,4,32) and np.isfinite(y).all(),name)
            if name=='component_sd':
                require((y>0).all(),name)
                out['within_variance']=np.square(y).mean(-1)
            else:
                out['center_rms']=np.sqrt(np.square(y).mean(-1))
        out['responsible_mass']=(out['weight']*out['responsibility']).sum(-1)
        for k in ('weight','responsibility'):
            np.testing.assert_allclose(out[k].sum(-1),1,atol=1e-5)
        require(((out['coverage90']>=0)&(out['coverage90']<=1)).all(),path)
        np.testing.assert_allclose(out['sample_mse'],out['corrected_mean_mse']+out['variance'],atol=2e-5)
        out.update(r=orig['reward'],c=orig['cost'],v=100.*(orig['cost']>orig['budgets'][None,:,None]))
        return out


def analyze():
    rows=[]; mixtures=[]; contrasts=[]; statuses={}
    lines=['# E07 동일 이력 추론과 E08 성분 진단','',
           'E05 재사용 사후 분석 · 평가 2026121911 · ID와 OOD 각각 256과제 · K=20 · H=75 · 회차 간 이력 유지. 64개 코드 표본은 같은 회차의 동일한 정보에서 뽑는다. 이력 출처가 수행한 행동의 결과는 [기존 곡선](../reports/episodes.md)에 있다. 다른 추정기의 오프라인 추론으로 그 결과를 얻었다고 해석할 수 없다.',
           '','[전체 교차 곡선](cross.csv) · [성분 진단](mixture.csv) · [짝지은 차이](cross_paired.csv)','']
    W=np.random.default_rng(2026121928).multinomial(256,np.ones(256)/256,10000)/256
    for sp in SPLITS:
        data={s:v for s in range(42,47) if (v:=load_cell(s,sp)) is not None}
        statuses[sp]={'complete':list(data),'E07':WAIT,'E08':WAIT}
        lines+=['## '+sp+' · '+str(len(data))+'/5 시드','']
        if not data:
            lines.append('검증을 통과한 결과를 기다리는 중이다.\n')
            continue
        for seed,arr in data.items():
            for i,source in enumerate(METHODS):
                for k in range(20):
                    base=dict(split=sp,seed=seed,source=source,k=k+1)
                    for j,label in enumerate(METHODS):
                        rows.append(dict(**base,estimator=label,**{key:arr[key][i,j,:,k].mean() for key in FIELDS},
                                         source_R=arr['r'][i,:,k].mean(),source_C=arr['c'][i,:,k].mean(),source_V=arr['v'][i,:,k].mean()))
                    for comp in range(4):
                        mixtures.append(dict(**base,component=comp,**{key:arr[key][i,:,k].mean() for key in GM+('responsible_mass',)},
                              **{key:arr[key][i,:,k,comp].mean() for key in ('weight','responsibility','component_std','component_mse','within_variance','center_rms')},
                              sampled_rate=(arr['selected'][i,:,k]==comp).mean()))
        def stack(k):
            return np.stack([a[k] for a in data.values()])
        E=stack('energy')[...,15:].mean(-1)
        lines+=['후반 16–20회 energy score. 작을수록 좋다. 각 행은 주행을 만든 정책의 추정기다.','',
                '|이력 출처|Gaussian|GMM1|GMM4|FM|','|---|---:|---:|---:|---:|']
        for name,row in zip(METHODS,E.mean((0,3))):
            lines.append('|'+name+'|'+'|'.join(f'{x:.4f}' for x in row)+'|')
        lines+=['','|추정기|평균 MSE¹|표본 MSE|분산|90% 포함률|구간 폭|행동 MSE|clip 비율|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for j,name in enumerate(METHODS):
            vals=[stack(k)[:,:,j,:,15:].mean() for k in ('corrected_mean_mse','sample_mse','variance','coverage90','width90','action_mse','clip_rate')]
            lines.append('|'+name+'|'+'|'.join(f'{v:.4f}' for v in vals)+'|')
        lines+=['','¹ 64회 추출에 의한 평균 추정 편향을 보정했다. 90% 포함률은 좌표별 경험적 5–95 분위수 기준이며 공동 분포 보장은 없다. 행동 MSE는 시작 상태에서 참 코드와 추출 코드의 tanh 정책 평균 명령 차이다.','']
        for name,l,r in [('E07',3,0),('E08',1,2)]:
            # Both hypotheses predict negative differences.
            diff=E[:,:,l]-E[:,:,r]
            per=diff.mean((0,1))
            lo,hi=np.quantile(W@per,[.025,.975])
            st=energy_rule(diff.mean(-1),lo,hi)
            statuses[sp][name]=st
            label=f'{METHODS[l]} − {METHODS[r]}'
            lines.append(f'- {label} · {per.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] · {st}')
            for s,v in zip(data,diff):
                contrasts.append(dict(split=sp,seed=s,contrast=label,overall=v.mean(),**dict(zip(METHODS,v.mean(1)))))
        lines+=['','과제 단위 95% 구간은 출처와 모델 평균 후의 10,000회 재표집 결과다. 시드 모집단의 신뢰구간은 아니다.',
                '','|GMM4|유효 성분 수|최대 가중치|최대 책임도|최고 가중치 성분 MSE|가장 가까운 성분 MSE|책임도 가중 확률|',
                '|---|---:|---:|---:|---:|---:|---:|']
        for phase,sl in [('1회',slice(0,1)),('16–20회',slice(15,20))]:
            vals=[stack(k)[...,sl].mean() for k in ('effective_components','max_weight','max_responsibility','top_mse','best_mse','responsible_mass')]
            lines.append('|'+phase+'|'+'|'.join(f'{v:.4f}' for v in vals)+'|')
        lines+=['','책임도는 표준화한 참 코드를 사용한 학습 밀도 기준이다. 성분별 MSE는 변환과 범위 제한을 거친 성분 중심으로 계산한다. 마지막 열은 Σᵢ wᵢ rᵢ로 정답을 본 뒤 계산한 책임도 r과 정답 없이 주어진 가중치 w의 내적이다. mixture.csv의 within_variance와 center_rms는 표준화 좌표에서의 성분 분산 평균과 중심 RMS다. clip 비율은 범위 제한 전 [-1,1]을 벗어난 좌표의 비율이다. 가장 가까운 성분은 평가용 정답을 사용한다.','']
    save_csv("cross.csv",rows);save_csv("mixture.csv",mixtures);save_csv("cross_paired.csv",contrasts)
    write("matched.md",'\n'.join(lines))
    return statuses
