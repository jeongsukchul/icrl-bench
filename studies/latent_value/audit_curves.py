"""Render seed-averaged ID and OOD curves. Keep seed-specific tables in the CSVs."""
from collections import defaultdict
import csv
from audit_transfer import DEST

def render():
    doc = ['# DarkPoint · E04, E10, E18 전 회차', '',
           '각 방법에서 시드에 같은 가중치를 부여했다. ID와 OOD는 각각 같은 256개 과제를 시드 간 공유한다. '
           'K=20, H=75. 회차 사이에 이력을 보존하고 매회 원예산을 적용한다. 위반은 Cost > 예산이다. '
           '누적 위반율의 분모는 k회까지 완료한 회차 수다. 전체 과제 중 한 번이라도 위반한 비율과 다르다.', '',
           'E04 평가 2026121801, E10 평가 2026122210, 두 실험 학습 42–44. E18 평가 2026122218, 학습 42–46.', '',
           'E18의 G는 Gaussian, F는 FM Euler 16이다. 첫 글자는 전반 5회, 둘째는 후반 15회에 쓰는 방법이다. '
           '추가로 계산한 gate는 한 번이라도 성공하면 G, 미발견이면 F다. reverse는 반대다. random은 같은 사용 비율로 무작위 배정한 기대값이다. '
           'gate, reverse, random은 모두 사후 분석이다.', '',
           '[원래 시드별 곡선](episodes.csv) · [사후 시드별 곡선](gate_episodes.csv) · [분석](../../../latent_diagnosis_20261218.md)', '']
    tables = defaultdict(list)
    for name in ['episodes.csv','gate_episodes.csv']:
        with (DEST/name).open() as f:
            for d in csv.DictReader(f):
                if d['seed']!='mean': continue
                if name=='gate_episodes.csv' and d['arm'].split('_')[1] in ('G','F'): continue
                tables[d['study'],d['split'],d['arm']].append(d)
    assert len(tables) == (6+12+4+6)*2
    for (study,split,arm), data in sorted(tables.items()):
        assert [int(d['k']) for d in data] == list(range(1,21))
        doc.extend([f'## {study} · {split} · {arm}', '',
                    '|k|Return|Cost|위반율|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율|',
                    '|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for d in data:
            vals = [d['k']]
            for key in ('reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation'):
                vals.append(f'{float(d[key]):.3f}' + ('%' if 'violation' in key else ''))
            doc.append('|'+'|'.join(vals)+'|')
        doc.append('')
    (DEST/'curves.md').write_text('\n'.join(doc), encoding='utf-8')

if __name__ == '__main__':
    render()
