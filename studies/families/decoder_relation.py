"""Exploratory paired cross-context error on saved first-success action predictions."""
from decoder_spec import *
import numpy as np
def paired(y,a):
    # Same queries and draw index. Each successful world appears once on each side.
    i=np.random.default_rng(ES).permutation(len(y))
    j=np.roll(i,-1)
    target=y[i]-y[j]
    error=(a[i]-a[j])-target[:,None]
    return np.mean(abs(target)),np.mean(abs(error))
def build():
    lines=['# 첫 성공 회차에서 두 세계 사이의 행동 차이 판독','',
           '사후 분석. 같은 평가 질의에서 두 세계의 Teacher 행동 차이와 판독 행동 차이 사이의 MAE다. 성공한 세계를 평가 시드로 한 번 섞고 다음 세계와 순환 짝지었다. 양쪽에 같은 번호의 이력 표본을 사용한다. 동일한 과제·시드·이력 출처 안에서 모든 비교군은 같은 짝을 사용했다. 쌍은 독립적이지 않으며 발견하지 못한 세계는 제외했다. 표본 개별 오차와 정답 코드 오차를 함께 보여준다.','',
           '|과제|분할|이력|추정기|표현|Teacher 차이 크기|정답 코드 Δ 오차|이력 Δ 오차|42|43|44|','|'+'---|'*11]
    for e,sp,h in itertools.product(TASK,SPLITS,HEADS):
        ref={}
        for v in CASES:
            values={src:[] for src in SOURCES}
            for s in SEEDS:
                with np.load(raw(E,s,name(e,v,h),sp)) as f:
                    for src in SOURCES:
                        ix=f[src+'_index']
                        if not len(ix):
                            values[src].append([np.nan]*3)
                            continue
                        y=f['teacher'][ix]
                        a=f[src+'_actions']
                        true=f['true_action'][ix,None]
                        scale,err=paired(y,a)
                        _,oracle=paired(y,true)
                        assert ref.setdefault((s,src),scale)==scale
                        values[src].append([scale,oracle,err])
            for src,x in values.items():
                x=np.array(x)
                row=np.r_[np.nanmean(x,axis=0),x[:,-1]]
                lines.append(f'|{TASK[e]}|{sp}|{src}|{h}|{v}|'+
                             '|'.join(f'{a:.4f}' if np.isfinite(a) else '—' for a in row)+'|')
    (D/'relation.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':build()
