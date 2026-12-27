"""Exploratory E07/08 contrasts, no new rollouts. Keep seeds as the unit of replication."""
import numpy as np

from evidence import ROOT, SPLITS, save_csv, sha, write


def split_difference(matrix):
    """Symmetric two-factor decomposition of FM[FM] minus Gaussian[Gaussian]."""
    gg, gf = matrix[0, 0], matrix[0, 3]
    fg, ff = matrix[3, 0], matrix[3, 3]
    estimator = ((gf - gg) + (ff - fg)) / 2
    source = ((fg - gg) + (ff - gf)) / 2
    np.testing.assert_allclose(estimator + source, ff - gg, atol=1e-10)
    return ff - gg, estimator, source, ff - fg - gf + gg


def routing(weights, mse):
    nearest = mse.argmin(-1)
    mass = np.take_along_axis(weights, nearest[..., None], axis=-1)[..., 0]
    return dict(top_hit=weights.argmax(-1) == nearest, mass=mass,
                weighted=(weights * mse).sum(-1), uniform=mse.mean(-1),
                best=mse.min(-1), effective=np.exp(-(weights * np.log(np.maximum(weights, 1e-30))).sum(-1)))


def explore():
    parts, mixtures, hashes = [], [], []
    fields = ('sample_mse', 'corrected_mean_mse', 'variance', 'energy', 'action_mse')
    for sp in SPLITS:
        for seed in range(42, 47):
            directory = ROOT/'matched'/str(seed)
            score = directory/f'scores_{sp}.npz'
            with np.load(score) as a, np.load(ROOT/'out'/f'inference_{seed}'/(sp+'.npz')) as original:
                hashes.append(dict(split=sp, seed=seed, score=sha(score), trace=str(a['trace_sha']),
                                   raw=str(a['original']), rms=a['checks'][:,0].max(), maximum=a['checks'][:,1].max()))
                reward = original['reward']
                seen = (reward.cumsum(-1) - reward) > 0
                gm = routing(a['weight'].astype(float), a['component_mse'].astype(float))
                late = np.broadcast_to(np.arange(20) >= 15, seen.shape)
                for phase, mask in [('first', np.broadcast_to(np.arange(20) == 0, seen.shape)),
                                    ('late', late), ('late_seen', late & seen), ('late_unseen', late & ~seen)]:
                    mixtures.append(dict(split=sp, seed=seed, phase=phase, n=int(mask.sum()),
                                         **{k: float(x[mask].mean()) if mask.any() else None for k,x in gm.items()}))
                for key in fields:
                    values = a[key].astype(float)
                    for label, sl in [('first', slice(1)), ('late', slice(15,20))]:
                        matrix = values[..., sl].mean((2,3))
                        own, estimator, source, interaction = split_difference(matrix)
                        parts.append(dict(split=sp, seed=seed, phase=label, metric=key, own=own,
                                          estimator=estimator, source=source, interaction=interaction,
                                          all_sources=(matrix[:,3]-matrix[:,0]).mean()))
    save_csv('replay_checks.csv',hashes)
    save_csv('decomposition.csv',parts)
    save_csv('routing.csv',mixtures)
    lines=['# 같은 이력을 주면 무엇이 달라지는가','',
           'E07·E08 이후의 사후 분석이다. 42–46, 평가 2026121911, 분할별 256과제, K=20, H=75, 이력 유지. 지표별 오차는 작을수록 좋다. 분산 자체에는 선호 방향이 없다.',
           '', '후반 16–20회차에 각자 만든 이력에서 FM과 Gaussian의 차이를 두 항으로 나눴다. '
           '행은 이력 출처, 열은 추정기다. G는 Gaussian, F는 FM이다. 64개 새 표본으로 계산해 실제 행동에 사용된 E05 단일 표본 수치와 차이가 있다.',
           '', '- 추정기 항 = ((GF − GG) + (FF − FG)) / 2',
           '- 이력 출처 항 = ((FG − GG) + (FF − GF)) / 2',
           '- 두 항의 합 = FF − GG. 상호작용을 반씩 나눈 기술 통계다. 경로에 따른 선택 편향이 있어 인과적 매개 효과로 볼 수 없다.',
           '- 네 출처 열은 GMM1과 GMM4까지 포함한 E07 주 비교다. 괄호는 차이가 음수인 학습 시드 수다.','']
    for sp in SPLITS:
        lines.extend(['## '+sp,'','|지표|각자 이력|추정기 항|이력 출처 항|네 출처 평균|',
                      '|---|---:|---:|---:|---:|'])
        for key in fields:
            records=[r for r in parts if r['split']==sp and r['phase']=='late' and r['metric']==key]
            cells=[]
            for name in ('own','estimator','source','all_sources'):
                y=np.array([r[name] for r in records])
                cells.append(f'{y.mean():+.4f} ({(y<0).sum()}/5)')
            lines.append('|'+key+'|'+'|'.join(cells)+'|')
        lines.extend(['','|GMM4|최대 가중치 성분이 최근접인 비율|최근접에 준 확률|가중 MSE|균등 MSE|사후 최솟값|',
                      '|---|---:|---:|---:|---:|---:|'])
        for phase in ('first','late','late_seen','late_unseen'):
            records=[r for r in mixtures if r['split']==sp and r['phase']==phase and r['n']]
            cells=[f"{np.mean([r[k] for r in records]):.4f}" for k in ('top_hit','mass','weighted','uniform','best')]
            lines.append('|'+phase+'|'+'|'.join(cells)+'|')
        lines.append('')
    lines.extend(['성분 중심과 정답 사이의 좌표별 제곱오차를 평균했다. 가중 MSE는 성분 중심 MSE의 가중합이다. 균등 무작위 선택의 최근접 적중 확률은 0.25다. 정답 기준의 사후 최소값은 배포할 수 없다. seen은 회차 시작 전 목표에 한 번 이상 도달한 이력이며 분할 후 각 시드 안에서 해당 이력별로 평균했다.',
                  '', '[시드별 분해](decomposition.csv) · [성분 선택](routing.csv) · [재생 검증](replay_checks.csv)'])
    write('decomposition.md','\n'.join(lines))
