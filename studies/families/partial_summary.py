"""Incremental view of finalized reports, no new simulations. Unknown-field check is post hoc."""
import json,sys,time
from itertools import product
import numpy as np
from partial_spec import *

def truth(i,w):
    if i==136:
        with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as f:return f['physics'][w]
    if i==137:return np.c_[np.eye(3)[w[:,0].astype(int)],w[:,1]]
    if i==138:return w.reshape(len(w),18)/1.5
    if i==139:return w.reshape(len(w),6)/.195

def shared_prefix(i,head,sp):
    arms0=('Write','Input','Cond')
    chunks=[]
    for s in SEEDS:
        codes={}
        for a in arms0:
            with np.load(result(i,s,a+head,sp)) as f:
                z=f['executed']
                mask=f['mask']
                if a=='Write':
                    first=mask.any(-1).argmax(1)
                    ix=np.arange(len(first)),first
                    known=mask[ix]
                    target=truth(i,f['world'])
                else:
                    np.testing.assert_array_equal(mask[ix],known)
                    np.testing.assert_allclose(z[ix][known],codes['Write'][known],atol=1.e-6)
                codes[a]=z[ix]
        take=known.any(-1)&~known.all(-1)
        def mse(a):return (((codes[a]-target)**2*(~known)).sum(1)/np.maximum(1,(~known).sum(1)))[take]
        chunks.append(np.stack([mse(a) for a in arms0],1))
    y=np.concatenate(chunks,0)
    return len(y),y.mean(0) if len(y) else [np.nan]*3

def build(done):
    directory=REPO/'research/evidence/20261220_partial'
    directory.mkdir(exist_ok=True,parents=True)
    text=['# 확정값 보존과 미확정 성분 재추정','',
          '시드 42·43·44. 완료 보고서만 반영. 미완료는 대기 표시. 모든 이력은 회차 간 유지한다. 예산은 회차마다 초기화한다.',
          'Free는 매회 전체 예측, Write는 전체 예측 후 고정값 삽입, Input은 고정값을 입력하고 전체 예측 후 삽입, Cond는 미확정 부분만 예측한다. 같은 추정기 안에서 가중치와 난수를 공유한다. XLand는 공개 목표 선형항의 분리만 비교한다.',
          '[프로토콜](../../protocols/20261220_partial_context.md) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench) · [기존 First 결과](../20261220_retention/README.md)','',
          'Darkroom10은 첫 보상 후 목표 2차원이 모두 확인된다. 이후 미지 차원이 없어 같은 정책의 Write·Input·Cond가 동일하다. 훈련을 반복하지 않았다. [E133](../../../runs/track_a_1215/families_1218/reports/E133.md) · [전 회차](../../../runs/track_a_1215/families_1218/reports/E133/episodes.md)','']
    appendix=['## 첫 부분 확인 직후의 오차 · 사후 진단','',
              '이전 회차에서 처음으로 일부 성분이 관측됐고 아직 미지 성분이 있는 경우만 포함한다. 같은 추정기와 같은 훈련 시드 안에서 이전 행동을 결정한 코드와 첫 고정값이 동일하다. 아직 모르는 좌표의 실행 표본과 정답 사이 정규화 좌표당 제곱오차다. 예측 분포의 보정이나 다봉성 지표로 해석할 수 없다. 분모는 3시드의 과제·시드 쌍이며 서로 독립인 과제 수가 아니다. 추정기별 유효 집합도 다르다.',
              '','|과제|분할|방법|쌍|Write|Input|Cond|','|'+'---|'*7]
    for i,e in ENV.items():
        task=TASKS[e][0]
        text.append(f'## E{i} {task}')
        if i not in done:
            text+=['','검산 대기','']
            continue
        root='../../../runs/track_a_1215/families_1218/reports/E'+str(i)
        rawlines=out(i).joinpath('draft.md').read_text().splitlines()
        text+=['',*rawlines[2:6],f'[판정과 W&B 개별 링크]({root}.md) · [전 회차]({root}/episodes.md) · [시드별]({root}/seeds.md)','']
        table=[l for l in rawlines if l.startswith('|')]
        levels={tuple(l.split('|')[1:3]):l.split('|')[3:6] for l in table}
        for sp in SPLITS:
            text+=['### '+sp,'','셀은 누적 Return / 평균 Cost / 회차 위반율(%). 대시는 예산이 없는 과제.','',
                   '|방법|'+'|'.join(arms(i))+'|','|'+'---|'*(1+len(arms(i)))]
            for h in HEADS:
                text.append('|'+h+'|'+'|'.join(' / '.join(levels[sp,a+h]) for a in arms(i))+'|')
                if i!=140:
                    count,vals=shared_prefix(i,h,sp)
                    appendix.append(f'|{task}|{sp}|{h}|{count}|'+ '|'.join(f'{a:.5f}' for a in vals)+'|')
            text+=['',' · '.join(m+' '+' / '.join(levels[sp,m]) for m in DIRECT),'']
        text+=['|분할|차이|Δ Return|세계 95%|42 / 43 / 44|Δ 평균 Cost|Δ 위반율 %p|','|'+'---|'*7]
        text+=[l for l in table if ' − ' in l and l.split('|')[2].startswith('Cond') and (' − Write' in l or ' − Whole' in l or ' − Input' in l)]
        text.append('')
    path=directory/'README.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(text+appendix)+'\n')
    tmp.replace(path)
    print('published',path,done,flush=True)

if __name__=='__main__':
    last=None
    for _ in range(900):
        done=[i for i in ENV if out(i).with_suffix('.md').exists()]
        if last!=done:build(done)
        last=done
        if len(done)==len(ENV) or '--follow' not in sys.argv:break
        time.sleep(15)
