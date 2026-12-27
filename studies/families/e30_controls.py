"""Check the goal KDE detector and joint geometry code on explicit nulls."""
from e30_density import score,D
from e30_layout import failures
import numpy as np
from common import write

def controls():
    seed=2026122430
    rng=np.random.default_rng([seed,902])
    with np.load(D/'draws-fm-42.npz') as f:
        layouts=f['layout'].reshape(-1,9,2)
    assert len(layouts)==82 and not any(x.any() for x in failures(layouts).values())
    permuted=layouts.copy()
    permuted[:,1:]=permuted[:,1:][:,::-1]
    assert not any(x.any() for x in failures(permuted).values())
    mixed=np.empty((256,82,9,2))
    for i in range(256):
        for j in range(9):mixed[i,:,j]=layouts[rng.permutation(82),j]
    vals=failures(mixed)
    freq={k:float(v.mean()) for k,v in vals.items()}
    freq['valid']=float(1-np.logical_or.reduce(list(vals.values())).mean())
    noise=rng.normal(size=(256,512,2))
    rows=[]
    for width in (.12,.28):
        for sep in (0.,.50,.80,1.2):
            count=0
            for z in noise:
                points=width*z
                points[:256,0]+=sep/2
                points[256:,0]-=sep/2
                count+=int(all(score(points,np.zeros(2),b)[0] for b in (.10,.15)))
            rows.append((width,sep,count))
    write(D/'controls.json',seed=seed,stream=902,repetitions=256,xy=rows,slot_shuffle=freq)
    lines=['# E30 · 추가 검산','',
        '결과 확인 후 실시한 진단 코드 점검이다. 두 검산 모두 평가 난수 2026122430의 별도 스트림 902를 사용했다. 학습과 주행 판정은 바꾸지 않았다.','',
        '## 지도 배치 조건','',
        f"실제 보류 지도 82개와 같은 지도에서 위험 구역 번호를 역순으로 바꾼 82개는 모두 유효했다. 좌표쌍의 주변분포를 그대로 유지하고 9개 위치를 각각 독립적으로 과제 간 재배열했다. 256회 × 82개 중 유효한 지도 비율은 {freq['valid']:.2%}, 위험 구역 간 최소 간격 위반은 {freq['hazard_overlap']:.2%}였다. 이 검사는 실측 좌표를 사용한 주변분포 대조이며 학습 분포나 사후분포의 표본과 구분한다.",'',
        '## 목표 분리 검출','',
        '동일한 표준편차의 등방성 정규분포 두 개에서 각각 256개씩 생성했다. 중심 간격 0은 단봉이다. 각 조건을 256회 반복했다. 원래와 동일한 두 평활화 폭과 분리 기준을 적용했다. 이 검사는 2차원 목표 주변 분포에만 해당한다.','',
        '|군집 내 표준편차 m|목표 중심 간격 m|검출 횟수|검출률|','|---:|---:|---:|---:|']
    for w,s,n in rows:lines.append(f'|{w:.2f}|{s:.2f}|{n}/256|{n/256:.2%}|')
    (D/'controls.md').write_text('\n'.join(lines)+'\n')
    print(freq,rows)
if __name__=='__main__':controls()
