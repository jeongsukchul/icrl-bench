"""Descriptive secondary contrasts only. The two registered contrasts are in event_report."""
import json,sys
from event_spec import *
import numpy as np

def build(i):
    d=out(i)
    def row(*args):
        return '|'+ '|'.join(f'{x:.3f}' if isinstance(x,(np.floating,float)) else x for x in args)+'|'
    def table(s):return [row(s),row(*['---']*(1+s.count('|')))]
    lines=[f'# E{i} · {TASKS[ENV[i]][0]} 분포별 비교','',f'학습 시드 42·43·44, 평가 {ES[i]}. 회차 간 이력을 유지한다. 두 분할 모두 Cost와 안전 예산은 정의되지 않는다. 아래 차이는 사후 기술 통계다. [사전 판정](../E{i}.md) · [전 회차](episodes.md) · [적응 곡선](adaptation.png)','']
    jobs={(a['config']['method'],a['config']['seed']):v for a,v in json.loads((d/'entries.json').read_text())}
    for sp in SPLITS:
        val={}; diag={}
        for m in METHODS:
            x=[]
            for s in SEEDS:
                with np.load(raw(i,s,m,sp)) as f:x.append(f['reward'].astype(float).sum(1).mean())
                np.testing.assert_allclose(x[-1],jobs[m,s][-1][sp+'/cumulative_return'],atol=1e-6)
            val[m]=np.array(x)
            if m in DIRECT:continue
            diag[m]={k.split('/')[1]:np.mean([r[k] for s in SEEDS for r in jobs[m,s][1:]]) for k in jobs[m,42][1] if k.startswith(sp+'/')}
        lines+=['## '+sp,'',*table('분포|후보|AllMax|MinMax|MaxNLL|SumNLL|Sum−Max|Sum−DPT|Sum−ASTEROID|Sum−Max 학습 시드 순')]
        for n in NS:
            for src in SOURCES:
                a,b,c,x=[val[label(src,n,r)] for r in RULES]
                lines.append(row(src,str(n),a.mean(),b.mean(),c.mean(),x.mean(),(x-c).mean(),(x-val[DIRECT[0]]).mean(),(x-val[DIRECT[1]]).mean(),', '.join(f'{z:+.3f}' for z in x-c)))
        lines+=['',*(f'{m} 누적 Return {val[m].mean():.3f}.' for m in DIRECT),'',
                '아래는 각 채점법의 평균 누적 Return이다. 5개 분포에 동일 가중치를 주었다. 오른쪽은 SumNLL일 때 학습 제안 3종 평균과 단순 제안 2종 평균의 차이다.','',
                *table('후보|AllMax|MinMax|MaxNLL|SumNLL|Sum−Max|학습−단순')]
        for ns in [(4,),(64,),NS]:
            q=np.array([[[val[label(m,n,r)] for m in SOURCES] for n in ns] for r in RULES])
            a,b,c,x=q.mean((1,2))
            diff=q[-1,:,2:].mean((0,1))-q[-1,:,:2].mean((0,1))
            lines.append(row('·'.join(map(str,ns)),a.mean(),b.mean(),c.mean(),x.mean(),(x-c).mean(),diff.mean()))
            if len(ns)==2:print(i,sp,'A',x-c,'B',diff)
        lines+=['','첫 회차를 제외한 후보 진단이다. 불일치는 AllMax가 실제로 방문한 이력에서 두 점수의 선택 코드가 달라진 비율이다. 나머지는 SumNLL 주행에서 측정했다. 학습 코드 거리는 최근접 유클리드 거리이고 과제 간 비교할 수 없다.','',
                *table('분포|후보|불일치 %|고유 후보 수|학습 코드 거리|선택 전이당 NLL'+('|정답 포함 %|양립 선택 %' if i==162 else ''))]
        for n in NS:
            for src in SOURCES:
                a=diag[label(src,n,'AllMax')]
                x=diag[label(src,n,'SumNLL')]
                extra=[100*x['true_in_pool'],100*x['consistent_choice']] if i==162 else []
                lines.append(row(src,str(n),100*a['max_sum_change'],x['unique'],x['ref_distance'],x['nll_per_event'],*extra))
        lines.append('')
    (d/'comparison.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':build(int(sys.argv[1]))
