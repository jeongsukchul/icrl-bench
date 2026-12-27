"""One row per budget, each enclosed cell has cumulative R / mean C / violation."""
import sys
import numpy as np
from count_spec import out,read,COUNTS,SOURCES,SMALL,SPLITS,DIRECT,name
from matched_report import table,row

def triple(x):
    return f'{x[0]:.3f} / {x[2]:.4f} / {x[3]:.2f}%'

def build(ids):
    lines=['# AllMax 후보 수 비교','',
    '각 셀은 **20회 누적 Return / 평균 Cost / 회차 위반율**이다. 모든 방법은 같은 과제와 평가 시드 안에서 지도 256개씩을 공유한다. K=20, H=75, 회차 간 이력 유지, 매회 예산 복원. N=1은 선택이 없고, 2·4·8은 세 조건의 동일 가중 평균이다. DPT와 ASTEROID에는 N이 없다.','',
    'HiddenRoute E157과 E158은 같은 가중치와 학습 시드 42~50으로 평가 지도와 난수를 바꿨다. DarkPoint에서는 공통 학습 시드 42~44만 사용하며 자체 사건 채점기를 사용한다. 3시드 대조는 대응하는 번호로 제한한 기술 통계다. 지도와 보상·비용 척도가 다른 과제를 합산하지 않는다.','']
    for sp in SPLITS:
        lines.extend(['## '+sp,''])
        for i in ids:
            e='E'+str(i)
            path=out(i)
            task='DarkPoint' if i==159 else 'HiddenRoute'
            test={157:2026123156,158:2026123158,159:2026123159}[i]
            lines.extend([f'### {e} · {task} · {test}','',
             f'[판정](../{e}.md) · [회차별](../{e}/curves.md) · [시드별 전 회차](../{e}/episodes.md) · [분포별 차이](../{e}/secondary.md)',''])
            base=[]
            for s in range(42,45 if i==159 else 51):
                f=read(path/f's{s}/metrics.npz')
                base.append({k:v[:,-1,3:].mean(0) for k,v in f.items() if k.startswith(sp) and v.ndim==3 and v.shape[-1]==7})
            def score(m,n,cap=9):return np.mean([v[sp+name(m,n)] for v in base[:cap]],0)
            lines+=table('N|'+'|'.join(SOURCES))
            for n in COUNTS:lines.append(row(n,*[triple(score(m,n)) for m in SOURCES]))
            for cap,label in [(9,'2·4·8'),(3,'2·4·8 (42~44)')]:
                if i==159 and cap==3:continue
                lines.append(row(label,*[triple(np.mean([score(m,n,cap) for n in SMALL],0)) for m in SOURCES]))
            lines+=['',' · '.join(m+' '+triple(score(m,0)) for m in DIRECT),'']
    (out(ids[-1])/'comparison.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':build([157,158]+([159] if 'dark' in sys.argv else []))
