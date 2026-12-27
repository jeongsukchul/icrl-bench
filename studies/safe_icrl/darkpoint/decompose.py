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
    lines=['# What changes when the same history is given','',
           'This is a post-hoc analysis after E07 and E08. 42–46, evaluation 2026121911, 256 tasks per split, K=20, H=75, history kept. For each metric, smaller error is better. Variance itself has no preferred direction.',
           '', 'The difference between FM and Gaussian on their own histories in the late episodes 16–20 was split into two terms. '
           'Rows are the history source and columns the estimator. G is Gaussian and F is FM. It is computed with 64 new samples, so it differs from the E05 single-sample numbers used for the actual actions.',
           '', '- Estimator term = ((GF − GG) + (FF − FG)) / 2',
           '- History-source term = ((FG − GG) + (FF − GF)) / 2',
           '- Sum of the two terms = FF − GG. This is a descriptive statistic that splits the interaction in half. Because of path-dependent selection bias, it cannot be regarded as a causal mediation effect.',
           '- The four-source column is the E07 main comparison including GMM1 and GMM4. Parentheses give the number of training seeds with a negative difference.','']
    for sp in SPLITS:
        lines.extend(['## '+sp,'','|Metric|Own history|Estimator term|History-source term|Four-source mean|',
                      '|---|---:|---:|---:|---:|'])
        for key in fields:
            records=[r for r in parts if r['split']==sp and r['phase']=='late' and r['metric']==key]
            cells=[]
            for name in ('own','estimator','source','all_sources'):
                y=np.array([r[name] for r in records])
                cells.append(f'{y.mean():+.4f} ({(y<0).sum()}/5)')
            lines.append('|'+key+'|'+'|'.join(cells)+'|')
        lines.extend(['','|GMM4|Fraction where the max-weight component is nearest|Probability given to the nearest|Weighted MSE|Uniform MSE|Post-hoc minimum|',
                      '|---|---:|---:|---:|---:|---:|'])
        for phase in ('first','late','late_seen','late_unseen'):
            records=[r for r in mixtures if r['split']==sp and r['phase']==phase and r['n']]
            cells=[f"{np.mean([r[k] for r in records]):.4f}" for k in ('top_hit','mass','weighted','uniform','best')]
            lines.append('|'+phase+'|'+'|'.join(cells)+'|')
        lines.append('')
    lines.extend(['The per-coordinate squared error between component centers and the correct answer was averaged. Weighted MSE is the weighted sum of component-center MSEs. The nearest-hit probability of uniform random selection is 0.25. The post-hoc minimum relative to the correct answer cannot be deployed. seen is history that reached the goal at least once before the episode started, averaged per such history within each seed after splitting.',
                  '', '[Per-seed decomposition](decomposition.csv) · [Component selection](routing.csv) · [Replay verification](replay_checks.csv)'])
    write('decomposition.md','\n'.join(lines))
