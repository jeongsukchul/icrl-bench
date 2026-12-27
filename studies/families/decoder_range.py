"""Post hoc marginal coverage on DarkPoint training values. No changes to predictions."""
from decoder_spec import *
import numpy as np
import json

def main():
    ids=json.loads((ROOT.parent/'transfer_interventions_1217/estimator/inputs/split.json').read_text())['train']
    with np.load(REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz') as f:
        train=f['layout'][ids].reshape(-1,18)/1.5
    lo,hi=train.min(0),train.max(0)
    def metrics(pred,y):
        outside=(pred<lo)|(pred>hi)
        err=abs(pred-y)
        clipped=abs(np.clip(pred,lo,hi)-y)
        return [x[...,sl].mean() for sl in [slice(0,2),slice(2,None)] for x in (outside,err,clipped)]
    lines=['# DarkPoint · 학습 좌표 범위를 벗어나는 비율','',
           '사후 진단. 648개 학습 지도에서 각 좌표의 최솟값과 최댓값을 얻었다. ASTEROIDFull 첫 성공 회차의 동일한 세계만 사용했다. 16개 위험 좌표는 저장 순서에 맞췄다. 범위 밖은 개별 좌표 비율이다. 제한 MAE는 판독 출력을 그 범위에 자른 뒤 계산한 민감도 분석이며 실험 판정에 사용하지 않았다. 좌표 범위 안에 든다고 실제로 가능한 지도라는 보장은 없다.','',
           '|분할|표현|입력|목표 밖|목표 MAE|목표 제한 MAE|위험 밖|위험 MAE|위험 제한 MAE|','|'+'---|'*9]
    for sp,v in itertools.product(SPLITS,CASES):
        for h in ['실제 좌표','정답 코드',*HEADS]:
            if h=='실제 좌표' and v!=CASES[0]:continue
            rows=[]
            for s in SEEDS:
                with np.load(raw(E,s,name(80,v,h if h in HEADS else 'Gaussian'),sp)) as f:
                    ix=f['ASTEROIDFull_index']
                    c=f['ASTEROIDFull_context'][ix,None]
                    pred=(c if h=='실제 좌표' else f['reconstructed'][ix,None] if h=='정답 코드'
                          else f['ASTEROIDFull_draws1'][:,0])
                    rows.append(metrics(pred,c))
            a,b,d,e,g,k=np.mean(rows,0)
            lines.append(f'|{sp}|{v}|{h}|{a:.2%}|{b:.4f}|{d:.4f}|{e:.2%}|{g:.4f}|{k:.4f}|')
    (D/'ranges.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
