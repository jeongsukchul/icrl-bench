"""Descriptive counts and rankings from paired comparisons, with split-specific results."""
from audit_cross_task import D, f
import pandas as pd

def summary():
    a=pd.read_csv(D/'scores.csv')
    r=pd.read_csv(D/'ranks.csv')
    b=pd.read_csv(D/'deltas.csv')
    assert a.id.nunique()==11 and len(b)>2500
    rows=['# 대조별 일관성과 순위 변동','',
          '[해석](README.md) · [모든 방법의 지표](evidence.md) · [회차 비교](viewer.html)','',
          '판정 변경 없이 비교 가능 범위를 요약했다. 같은 설정에서 대응되는 두 방법의 누적 Return 차이를 사용한다. 평균 승수에는 작은 차이도 포함한다. 같은 계열의 설정을 포함하므로 각 행을 독립 시행의 통계 검정으로 해석할 수 없다. 시드 전승은 세 시드 모두 양수, 전패는 모두 음수다. 구간 열은 대응 시드와 세계를 교차 재표집한 95% 범위가 0을 벗어난 설정 이름이다. 다중 비교 보정 전이다.']
    pairs=[('ASTEROIDFull','DPTFull')]
    pairs.extend((m+'Full',m+'Short') for m in ['DPT','ASTEROID','Point','Gaussian1','FM1','HT'])
    pairs.extend([('FM1Full','PointFull'),('Gaussian1Full','PointFull'),('FM1Full','Gaussian1Full'),('FM8Full','Gaussian8Full'),('FMStudent','FM1Full')])
    for m in ['FM','Gaussian']:
        pairs.extend([(m+'8Full',m+'1Full'),(m+'1FullHold',m+'1Full'),(m+'1FullZ',m+'1Full')])
    for n in ['BC','Adapt','Visit','Est']:
        pairs.extend([(n+'FM',n+'Gaussian'),(n+'FM',n+'Point'),(n+'Gaussian',n+'Point')])
    for A,B in [('Adapt','BC'),('Visit','Adapt'),('Est','Visit'),('Est','Adapt')]:
        pairs.extend((A+m,B+m) for m in ['Point','Gaussian','FM'])
    for sp in ['OOD','ID']:
        rows.extend(['','## '+sp,'','|A − B|설정 수|평균 승/동/패|시드 전승/전패|구간이 양수|구간이 음수|','|---|---:|---:|---:|---|---|'])
        for A,B in pairs:
            x=b[(b.split==sp)&(b.A==A)&(b.B==B)]
            if x.empty:continue
            sign=[(x.delta>0).sum(),(x.delta==0).sum(),(x.delta<0).sum()]
            pos=', '.join(x.task[x.crossLo>0]) or '—'
            neg=', '.join(x.task[x.crossHi<0]) or '—'
            rows.append(f"|{A} − {B}|{len(x)}|{'/'.join(map(str,sign))}|{sum(x.wins==3)}/{sum(x[['s42','s43','s44']].max(axis=1)<0)}|{pos}|{neg}|")
        rows.extend(['','### 공통 18행 내 Return 1위','',
             '최고 평균 성적은 안전 과제에서 누적 Return / 평균 Cost / 회차 위반율, 그 밖은 누적 Return / 회차 성공률이다. 마지막 열은 학습 시드 쌍마다 계산한 순위 상관의 평균이다. 1위가 같아도 그 아래 순위는 바뀔 수 있다.','',
             '|설정|평균 1위|성적|42|43|44|한 시드 제외 시 평균 1위 유지|순위 상관|','|---|---|---:|---|---|---|---:|---:|'])
        for v in r[(r.split==sp)&(r.panel=='18')].itertuples():
            t=a[(a.seed=='mean')&(a.task==v.task)&(a.split==sp)&(a.method==v.winner)].iloc[0]
            score=f'{t.R:.3f} / '+(f'{t.C:.3f} / {t.V:.2f}%' if pd.notna(t.C) else f'{t.S:.2f}%')
            rows.append(f'|{v.task}|{v.winner}|{score}|{v.s42}|{v.s43}|{v.s44}|{v.leave_one_out}/3|{v.rank_corr:.2f}|')
    (D/'overview.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':summary()
