"""Descriptive comparison across independently generated goal sequences."""
from prefix_spec import raw,out,SEEDS,SPLITS,digest
from usage_spec import src,methods
import numpy as np
import json
def build():
    lines=['# 순차 Reacher 4·5·10목표 비교','',
           '모두 시드 42·43·44, ID·OOD 각 256목표열, K3 H300, 공개 이력 유지. 비용·위반율 미정의. 평가 4목표 2026122519, 5목표 2026122518, 10목표 2026122513. 외곽 고리를 OOD로 표기했다. 목표 수마다 별도 추출·학습한 결과이며 동일 세계의 길이만 바꾼 실험으로 해석하지 않는다. 목표 수에 따라 입력 크기, 완주 난이도, 완주 후 잔여 시간도 달라진다.',
           '[4목표 전 회차](episodes.md) · [5목표 전 회차](../E118/episodes.md) · [10목표 전 회차](../E117/episodes.md)','',
           'Current, Shift, All, Full은 Point·Gaussian·FM별 성능의 동일 가중 평균이다. 실행 시 표본 평균을 쓰지 않았다.','',
           '|분할|목표 수|방법|누적 Return|평균 도달 수|회차 완주 %|1회차 도달|2회차 도달|3회차 도달|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for sp in SPLITS:
        for n,e in ((4,119),(5,118),(10,117)):
            files=json.loads((out(e)/'check.json').read_text())['sha256']
            values={}
            for m in methods(117):
                rows=[]
                for s in SEEDS:
                    f=raw(src(117,m) if e==117 else e,s,m,sp)
                    assert digest(f)==files[f.name]
                    with np.load(f) as d:
                        p=d['progress']
                        assert np.array_equal(p==n,d['success'])
                        rows.append([d['reward'].sum(-1).mean(),p.mean(),100*(p==n).mean(),*p.mean(0)])
                values[m]=np.mean(rows,axis=0)
            for label in ('Current','Shift','All','Full'):
                v=[values[label+k] for k in ('Point','Gaussian','FM')] if label!='Full' else [values[k] for k in ('PointFull','Gaussian1Full','FM1Full')]
                values[label]=np.mean(v,axis=0)
            for m,v in values.items():lines.append(f'|{sp}|{n}|{m}|'+''.join(f'{x:.4f}|' for x in v))
    (out(119)/'cross_n.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':build()
