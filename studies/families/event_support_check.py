"""Post-hoc E162 support stratification, conditioned on identical AllMax prefixes."""
import numpy as np
from event_spec import *
with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as f:t=f['t']
d=out(162)
lines=['# E162 · 동일 후보에서의 정답 규칙 선택률','','사후 기술 통계. 42·43·44, 각 분할 1536개. AllMax 주행에서 2~10회차 선택 직전의 공통 후보에 MaxNLL과 SumNLL을 각각 적용했다. 정답이 없는 경우에는 모순되는 이력의 개수를 측정한다. 정답으로 선택하거나 정책을 다시 실행하지 않았다. 누적 Return의 원인 분해가 아니다.','','|분할|후보|정답 포함|접두 수|최대 정답 선택 %|누적 정답 선택 %|최대 모순 수|누적 모순 수|','|---|---|---|---|---|---|---|---|']
for sp,n in product(SPLITS,NS):
 rows=[]
 for s,m in product(SEEDS,SOURCES):
    with np.load(raw(162,s,label(m,n,'AllMax'),sp)) as f:
        w=f['world'][:,None]
        axis,a=f['order'],f['action']
        obs=t[w,axis,a]
        errors=t[np.arange(48),axis[...,None],a[...,None]]!=obs[...,None]
        counts=errors.cumsum(1)-errors
        ids=f['sig'].astype(int)
        chosen=np.take_along_axis(ids,f['ix'][:,:,2:],axis=-1)
        rows.append(np.concatenate(((ids==w[...,None]).any(-1,keepdims=True),chosen==w[...,None],np.take_along_axis(counts,chosen,axis=2)),axis=-1)[:,1:].reshape(-1,5))
 rows=np.vstack(rows)
 for positive in (1,0):
    v=rows[rows[:,0]==positive]
    vals=v.mean(0)[1:]*[100,100,1,1]
    lines.append(f'|{sp}|{n}|{positive}|{len(v)}|'+ '|'.join(f'{z:.4f}' for z in vals)+'|')
print(*lines[-4:],sep='\n')
(d/'support.md').write_text('\n'.join(lines)+'\n')
