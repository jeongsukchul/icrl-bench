"""Aggregate fork curves across seeds without joining independent outcomes."""
from matched_report import *
def curves():
    items=json.loads((D/'entries.json').read_text())
    rows={(m['config']['method'],m['config']['seed']):r for m,r in items if m['job_type']=='eval'}
    cols=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')
    lines=[f'# E{E} · 동일한 실패 이력에서 한 회차를 분기한 결과','',
           f'시드 42~50, 평가 {ES}, ID·OOD 각각 256지도, K20 H75. 첫 회차는 빈 이력, 이후에는 직전까지 성공 없는 지도의 분기 결과만 표시한다. 서로 다른 k를 잇는 주행이 아니다. 누적치는 원래 실패 이력과 해당 분기만 합쳤다. 후반에는 남은 지도가 달라진다. 시드 동등 가중, 이름에 추정기가 없으면 확률형 세 추정기 평균이다.','']
    for sp in SPLITS:
        lines+=['## '+sp,'',*table('방법|k|지도·시드 쌍|분기 Return|Cost|회차 위반 %|접두 포함 누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %')]
        for m in ('Target','Matched','Base',*DIRECT,*(a for a,s in rows if s==42 and a not in DIRECT)):
            names=[m+h for h in HEAD] if m in ARMS else [m]
            for t in range(20):
                n=sum(rows[names[0],s][t][sp+'/n'] for s in SEEDS)
                vals=np.mean([[rows[a,s][t][sp+'/'+f] for f in cols] for s in SEEDS for a in names],0)
                lines.append(row(m,t+1,n,*vals))
        lines+=['']
    (D/'curves.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':curves()
