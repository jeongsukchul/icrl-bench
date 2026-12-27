"""E62 Teacher codes versus archived E58 controls. No extra baseline jobs."""
import json

import numpy as np

from belief_specs import SEEDS, base, es, fits, methods, raw
from common import ROOT, SPLITS
from results import csvout, curves, outdir
from reuse_spec import sha
from shape_publish import report

EXP = 'E62'
REF = 'E58'
PRIMARY = ('FM8', 'E58 FM8')
SECONDARY = ('FM8', 'Gaussian8')


def contrast(delta):
    # Within-task contrasts, then training seeds, then resample order blocks.
    assert delta.shape == (3, 1536)
    blocks = delta.mean(0).reshape(32, 48).mean(1)
    rng = np.random.default_rng(es(EXP))
    lo, hi = np.quantile(rng.choice(blocks, (2000, 32)).mean(1), [.025, .975])
    wins = int((delta.mean(1) > 0).sum())
    effect = blocks.mean()
    passed = wins == 3 and effect >= 1.5 and lo > 0
    decision = '통과' if passed else '실용 우위 기각' if hi < 1.5 else '미결'
    return effect, lo, hi, wins, decision


def paired_results(metrics, sp, paths):
    previous = json.loads((outdir(REF)/'check.json').read_text())['sha256']
    with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as control:
        rewards = control['r']
    reference = None
    for exp in (REF, EXP):
        for method in methods(exp):
            results = []
            for seed in SEEDS:
                path = raw(exp, seed, method, sp)
                if exp == REF:
                    assert sha(path) == previous[path.name]
                else:
                    paths.append(path)
                values, world = metrics(exp, seed, method, sp)
                if reference is None:
                    reference = world
                for key in ('world', 'order'):
                    np.testing.assert_array_equal(world[key], reference[key])
                with np.load(path) as data:
                    actions = data['actions']
                    assert ((0 <= actions) & (actions < 6)).all()
                    r = rewards[world['world'][:,None],world['order'],actions]
                np.testing.assert_array_equal(r, values['return'])
                np.testing.assert_array_equal(r == 15, values['success'])
                results.append(values)
            name = method if exp == EXP else 'E58 ' + method
            yield name, {key: np.stack([v[key] for v in results]) for key in values}


def summarize_teacher(metrics, entries):
    d = outdir(EXP)
    lines = ['# E62 · Alchemy 전체 규칙 Teacher latent', '',
             'E11 Full의 시드별 표준화된 32차원 코드를 추정한다. E58은 9차원 원본 규칙 대조다. '
             '각 추정기는 2000회, 각 Student는 행동 모방 4000회, batch 64다. 한 표본과 여덟 표본은 추정기를 공유한다. '
             '여덟 표본은 개별 토큰이다. Exact8은 공개 관측과 양립하는 규칙 8개를 뽑아 같은 공간에 표시한다.',
             '학습 시드 42·43·44, 평가 2026122458. 분할별 48개 규칙 × 32개 순서 = 1536과제. '
             'K=10, H=2, 최근 10개 전이를 회차 간 유지한다. OOD는 축 순서를 모아서 제시한다. 비용·예산·위반율은 정의되지 않는다.',
             'E58 대조군은 저장 결과를 재검산했다. DPT와 HT는 규칙 추정 표적이 없다. '
             '목표의 차원과 스케일, 감독 정보와 관련 가중치 수가 바뀐다. 동일한 난수 키라도 잡음 벡터는 달라진다.',
             '[전 회차](E62/episodes.md) · [시드별](E62/seeds.csv) · [학습](E62/validation.csv) · '
             '[기존 대조군과 W&B](E58.md) · [설계 검토](../checks/E62-design.md)']
    paths, seeds, verdicts, episodes = [], [], [], ['# E62 전 회차']
    for sp in SPLITS:
        lines += ['', f'## {sp}', '', '|방법|누적 Return|평균 성공률|42 / 43 / 44 Return|',
                  '|---|---:|---:|---|']
        totals = {}
        for name, values in paired_results(metrics, sp, paths):
            totals[name] = values['return'].sum(2)
            scores = ' / '.join(f'{v:.3f}' for v in totals[name].mean(1))
            mean = curves({k:v.mean(0) for k,v in values.items()})
            lines.append(f"|{name}|{totals[name].mean():.3f}|{mean['mean_success'][-1]:.2%}|{scores}|")
            episodes += ['',f'## {sp} · {name}','','|k|'+'|'.join(mean)+'|','|---|'+'---:|'*len(mean)]
            for i in range(10):
                episodes.append(f'|{i+1}|'+'|'.join(f'{v[i]:.5f}' for v in mean.values())+'|')
            for i,seed in enumerate(SEEDS):
                per_seed = curves({k:v[i] for k,v in values.items()})
                for t in range(10):
                    seeds.append(dict(split=sp,method=name,seed=seed,episode=t+1,
                                      **{k:float(v[t]) for k,v in per_seed.items()}))
        lines += ['', '|누적 Return 차이|평균|95% 대응 구간|개선 시드|판정|', '|---|---:|---|---:|---|']
        passed = []
        pairs = [PRIMARY, SECONDARY, ('FM8','FM1'), ('FM8','E58 DPT'), ('FM8','Point')]
        pairs += [(m,'E58 '+m) for m in methods(EXP) if m!='FM8']
        for a,b in pairs + [('FM8−Gaussian8 차이의 변화',None)]:
            delta = (totals[a]-totals[b] if b else
                     totals['FM8']-totals['Gaussian8']-totals['E58 FM8']+totals['E58 Gaussian8'])
            effect,lo,hi,wins,decision = contrast(delta)
            name = a+' − '+b if b else a
            if sp=='ID' and (a,b) in (PRIMARY, SECONDARY):
                passed.append(decision=='통과')
                verdicts.append(f'{name} {decision}')
            else:
                decision='보조'
            lines.append(f'|{name}|{effect:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{wins}/3|{decision}|')
        if sp=='ID':
            eligible = all(passed) and totals['FM8'].mean() >= max(totals[m].mean() for m in ('FM1','E58 DPT'))
            verdicts.append('FM 확대 재검토 가능' if eligible else 'FM 확대 조건 미충족')
    lines.insert(2, '**'+' · '.join(verdicts)+'**')
    lines += ['', '주 비교는 FM8의 표적 교체다. ID +1.5 이상, 세 시드 개선, 구간 하한 양수가 통과 기준이다. '
              '32개 순서 블록을 2000회 재표집했다. 학습 시드 불확실성과 다중 비교 보정은 포함하지 않는다.',
              '로컬 W&B에서 job_type=train의 train/updates 대비 train/loss, eval의 ID/episode 및 OOD/episode 대비 '
              'cumulative_return을 config.method로 묶는다. 원본 대조는 E58이다.']
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    csvout(d/'seeds.csv',seeds)
    rows = [dict(seed=s,method=m,**json.loads((base(EXP,s)/(m+'.json')).read_text())['logs'][-1])
            for s in SEEDS for m in fits(EXP)+methods(EXP)]
    fields = sorted(set().union(*rows))
    csvout(d/'validation.csv',[{k:row.get(k,'') for k in fields} for row in rows])
    assert len(paths)==36
    report(EXP, lines, verdicts, paths, lambda:entries(EXP))
