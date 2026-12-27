"""Exploratory episode-to-episode reuse, conditional on reaching a goal slot."""
import numpy as np
from reacher4_report import D,load,SEEDS,SPLITS,arms
def revisit():
    text=['# E119 · 이전 회차에서 도달했던 목표를 다시 찾았는가','',
          '사후 분석. 학습 42·43·44, 평가 2026122519, ID·OOD 각 256열, K=3 H=300. 회차 간 이력 유지. 예산·비용 미정의. 이전 회차 중 한 번이라도 도달한 순번과 처음 도전하는 순번을 구분한다. 해당 순번에서 행동을 시작한 경우만 세며 회차 마지막 전이에 앞 목표를 달성해 다음 목표를 시도할 시간이 없다면 제외한다. 추정 오차는 해당 순번을 시작할 때 한 번만 계산한다. Shift도 선택 전 실제 순번을 기준으로 계산했다. 재방문한 목표는 더 쉬울 수 있고, 방법마다 방문 상태와 남은 시간이 다르다.','',
          '|분할|방법|이전 회차 도달|시도|성공 %|시작 오차 m|반경 내 %|남은 스텝|','|---|---|---|---:|---:|---:|---:|---:|']
    for sp in SPLITS:
        for m in arms:
            groups=[[],[]]
            for s in SEEDS:
                a=load(s,m,sp)
                slots=a['slots'].reshape(256,3,300)
                best=np.maximum.accumulate(a['progress'],axis=1)
                for k in [1,2]:
                    for idx in range(4):
                        hit=slots[:,k]==idx
                        for past in [0,1]:
                            i=np.where(hit.any(1)&((best[:,k-1]>idx)==past))[0]
                            t=hit[i].argmax(-1)
                            err=np.full(len(i),np.nan)
                            if a['estimates'].size and m!='Zero':
                                z=a['estimates'][i,t+300*k,2*idx:2*idx+2]*.195
                                err=np.linalg.norm(z-a['world'][i,idx],axis=1)
                            groups[past].append(np.c_[a['progress'][i,k]>idx,err,300-t])
            for group,buf in zip(['미도달','도달'],groups):
                y,e,t=np.concatenate(buf).T
                stat=f'{e.mean():.4f}|{(e<.05).mean()*100:.2f}' if np.isfinite(e).all() else '—|—'
                text.append(f'|{sp}|{m}|{group}|{len(y)}|{100*y.mean():.2f}|{stat}|{t.mean():.1f}|')
    (D/'revisit.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':revisit()
