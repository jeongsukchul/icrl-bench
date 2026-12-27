"""Check E126 train logs against the declared loss and expose active terms only."""
from decoder_spec import *
import json, numpy as np
def check():
    lines=['# Decoder 학습 항 검산','','표는 마지막 100 업데이트의 평균이다. 학습 분할에서 기록한 손실이며 평가 점수가 아니다. 절대 행동과 행동 차이는 같은 head에서 계산하므로 Act의 행동 차이와 Delta의 절대 행동도 참고로 적었다. 행동 차이는 0.5 × MSE다. Delta는 관측마다 공통으로 더해지는 항을 식별하지 못한다.','',
           '|과제|시드|표현|위치|보상|비용|절대 행동|행동 차이|좌표|KL|','|'+'---|'*10]
    for e,s,v in itertools.product(TASK,SEEDS,CODECS):
        f=file(e,s,v,'Codec')
        d=json.loads(f.with_suffix('.json').read_text())
        assert d['sha']==digest(f) and d['protocol']==digest(PLAN)
        assert len(d['rows'])==40
        for r in d['rows']:
            x,reward,cost,act,delta,c,kl=[r['train/'+k] for k in ('xy','reward','cost','absolute','difference','coordinate','kl')]
            event=(x+reward+cost)/3
            joint=(event+delta)/2
            obj=dict(Var=(x+reward)/2,Event=event,Act=act,Delta=delta,Joint=joint,JointC=(joint+c)/2)[v]
            np.testing.assert_allclose([r['train/reconstruction'],r['train/loss']],[obj,obj+.01*kl],atol=2.e-6)
        view=[v in ('Var','Event','Joint','JointC')]*2+[v in ('Event','Joint','JointC')]+[v in ('Act','Delta','Joint','JointC')]*2+[v=='JointC',True]
        line='|'.join(f'{a:.5f}' if select else '—' for a,select in zip([x,reward,cost,act,delta,c,kl],view))
        lines.append(f'|{TASK[e]}|{s}|{v}|{line}|')
    (D/'objectives.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':check()
