"""Descriptive, post-hoc timing breakdown for E173. No refitting or task selection."""
import numpy as np
from length_spec import *

def decompose():
    d=out(173)
    verify=json.loads((d/'check.json').read_text())['sha256']
    lines=['# E173 최초 발견과 이후 손실 · 사후 분석', '',
           '각 과제에서 최초 성공 회차부터 끝까지 남은 기회 수를 센다. 한 번도 성공하지 못하면 0이다. 기회에서 최초 성공 뒤의 실패를 빼면 누적 Return이다. 과제별로 계산하고 세 학습 시드와 지도를 동일 가중했다. 발견된 과제 구성이 달라 개입 효과로 해석할 수 없다.',
           '학습 42·43·44, 평가 2026123573. 분할별 256개, K20, H=L. 회차 간 이력 유지, 매회 예산 0. [전 회차](episodes.md) · [주 판정](../E173.md)', '',
           '|분할|L|방법|누적 Return|평균 Cost|위반율 %|5회 내 발견 %|20회 내 발견 %|기회|발견 뒤 실패|','|---'*10+'|']
    for sp in SPLITS:
        for l in sorted(LENS):
            for m in (*ARMS,*LAST):
                values=[]
                for s in SEEDS:
                    path=raw(173,s,f'L{l:02d}'+m,sp)
                    assert digest(path)==verify[path.name]
                    with np.load(path) as f:
                        r=f['reward']
                        c=f['cost']
                        known=r.cumsum(1)>0
                        chance=known.sum(1)
                        missed=(known & (r==0)).sum(1)
                        np.testing.assert_array_equal(chance-missed,r.sum(1))
                        values.append([r.sum(1).mean(),c.mean(),100*(c>f['budget'][:,None]).mean(),
                                       100*known[:,4].mean(),100*known[:,-1].mean(),chance.mean(),missed.mean()])
                lines.append(f'|{sp}|{l}|{m}|'+ '|'.join(f'{a:.4f}' for a in np.mean(values,axis=0))+'|')
    (d/'discovery.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':decompose()
