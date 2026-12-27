"""Exploratory matched five-episode follow-up on stored E123 draws."""
from itertools import product
import numpy as np
from reward_transfer import TASK, HEADS, SEEDS, SPLITS, SOURCES, out, raw


def main():
    lines = [
        '# E123 · 첫 성공 뒤 5회 추적 가능 이력의 대응 비교',
        '',
        '사후 분석. 각 시드와 출처에서 첫 성공 뒤 5회가 남은 동일 이력만 세 시점에 사용했다. 빈 셀은 제외하고 셀별 평균을 동일 가중했다. 이력 수는 시드·출처에 걸친 합계다. 5회 후 가림은 그때까지의 모든 성공 보상을 제거하므로 반복 성공도 포함한다. 첫 보상 하나를 기억하는 기간으로 해석할 수 없다.',
        '',
        '|과제|분할|추정기|이력|셀|직전 MAE|성공 회차 종료 MAE|5회 뒤 MAE|종료 시 가림 효과|5회 뒤 가림 효과|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for task, split, method in product(TASK.values(), SPLITS, HEADS):
        pairs = []
        n = 0
        for seed in SEEDS:
            with np.load(raw(123, seed, task + method, split)) as archive:
                for source in SOURCES:
                    valid = archive[source + '_valid_late']
                    if not valid.any():
                        continue
                    n += valid.sum()
                    phase = np.stack([archive[f'{source}_2000_{i}'][valid, :2, 0].mean(0)
                                      for i in range(3)])
                    assert phase[0, 0] == phase[0, 1]
                    pairs.append(np.r_[phase[:, 0], phase[1:, 1] - phase[1:, 0]])
        values = '|'.join(f'{v:.5f}' for v in np.mean(pairs, 0))
        lines.append(f'|{task}|{split}|{method}|{n}|{len(pairs)}|{values}|')
    (out(123) / 'followup.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
