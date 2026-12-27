"""Paired backend sensitivity for the frozen-policy interventions."""
from control_checks_report import *
doc=['# E115 · 같은 엔진에서 다시 비교','',
'사후 민감도 검산. E89의 ASTEROIDFull과 같은 가중치, 원본 ID/OOD 각 50개 목표, 3시드, K=10 H=500, 실행 행동·보상과 관측 이력을 모두 유지. 시뮬레이션과 수치 연산을 가속했다. 비용·예산 없음.','',
'동일 행동열 3,000스텝에서 원본과 관측 차이 0, 보상 최대 오차 8.58×10⁻⁷ 미만, 성공 판정 일치. 정책이 각자 행동을 결정하는 재실행에서는 수치 오차가 누적될 수 있다. 재실행은 독립 학습 시드로 세지 않았다.','']
for sp in SPLITS:
    doc.extend(['## '+sp,''])
    def stack(m,f):return np.stack([read(115,s,m,sp)[f] for s in SEEDS])
    y0=stack('ASTEROIDFull','success')
    yr=stack('Replay','success')
    doc.append('기존 성공 판정과 재실행이 다른 회차 수는 '+str(int((y0!=yr).sum()))+'/1500. 회차별 불일치 수는 '+', '.join(map(str,(y0!=yr).sum((0,1))))+'.')
    doc+=['','|방법|누적 Return|성공 %|회차 1 성공 %|준비 %|전문가 스텝 %|전환 횟수/회차|','|---|---:|---:|---:|---:|---:|---:|']
    for m in ['ASTEROIDFull','Replay',*PUSH[:3]]:
        r=stack(m,'reward');y=stack(m,'success')
        aux='—|—|—' if m=='ASTEROIDFull' else f"{100*stack(m,'ready').mean():.3f}|{100*stack(m,'share').mean():.3f}|{stack(m,'switches').mean():.3f}"
        doc.append(f'|{m}|{r.sum(-1).mean():.3f}|{y.mean()*100:.3f}|{y[:,:,0].mean()*100:.3f}|{aux}|')
    doc+=['','성공률 차이(%p)와 4천회 시드·과제 교차 재표집 95% 구간','']
    for m in PUSH[:3]:
        y=stack(m,'success')
        for b,ref in [('Replay',yr),('ASTEROIDFull',y0)]:
            _,v=contrast(115,y.mean(-1)*100,ref.mean(-1)*100)
            doc.append(f'- {m} − {b} · {v}')
    doc.append('')
doc+=['개입은 매 시점 자세에 따라 다시 전환한다. 따라서 ExpertApproach는 다시 접근하고 내려오는 과정도 돕는다. 정확한 목표는 ExpertPush의 밀기 명령에만 필요하다. 밀기 자세 이전에 막힌 회차가 많아 ExpertPush의 효과가 작아도 밀기 기술이 충분하다고 판단할 수 없다.']
(out(115)/'replay.md').write_text('\n'.join(doc)+'\n')
