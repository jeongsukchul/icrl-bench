"""First-success comparison by estimator and decoder. Uses validated seed tables."""
from decoder_spec import *
import numpy as np

def summary():
    lines=['# E126 · 첫 성공 회차 직후의 추정과 행동 판독','',
           '세계별 32개 표본 오차, 시드별 성공 세계, 유효 학습 시드 순으로 평균했다. 각 칸은 **목표 MAE / 행동 MAE / 보조 지표**다. 보조는 HiddenRoute에서 통로 정확도(↑), DarkPoint에서 위험 좌표 MAE(↓)다. 성공 이력이 없는 경우는 제외했다. * 표시는 정답 코드의 판독 또는 활성 차원 기준을 통과하지 못해 해당 표현에 대한 결론을 보류한다. 행동은 공통 관측 16개에서 측정했으며 정책은 학습하지 않았다.','']
    data={}
    for row in (D/'seeds.md').read_text().splitlines():
        a=row.split('|')[1:-1]
        if len(a)!=19 or a[6]!='1' or int(a[7])==0:continue
        data.setdefault(tuple(a[:5]),[]).append([float(a[i]) for i in [8,18,15]])
    bad=set()
    for row in (D/'codec.md').read_text().splitlines():
        a=row.split('|')[1:-1]
        if len(a)==12 and a[0] in TASK.values() and (a[9]!='통과' or int(a[5])==0):
            bad.add(tuple(a[:3]))
    for src,t,split in itertools.product(('ASTEROIDFull','DPTFull'),TASK.values(),SPLITS):
        lines.extend([f'## {t} · {split} · {src}','','|복원 대상|Gaussian|GMM4|FM|','|---|---:|---:|---:|'])
        for v in CASES:
            vals=[]
            for h in HEADS:
                r=data[t,split,src,v,h]
                assert len(r)==(2 if t=='HiddenRoute' and src=='DPTFull' else 3)
                x,y,z=np.mean(r,axis=0)
                vals.append(f'{x:.3f} / {y:.3f} / '+(f'{z:.1%}' if t=='HiddenRoute' else f'{z:.3f}'))
            lines.append('|'+v+(' *' if (t,split,v) in bad else '')+'|'+'|'.join(vals)+'|')
        lines+=['']
    (D/'summary.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':summary()
