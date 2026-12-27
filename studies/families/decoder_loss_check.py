"""Check E126 train logs against the declared loss and expose active terms only."""
from decoder_spec import *
import json, numpy as np
def check():
    lines=['# Decoder training term check','','The table is the mean over the last 100 updates. These are losses recorded on the training split, not evaluation scores. Absolute action and action difference are computed from the same head, so the action difference of Act and the absolute action of Delta are also listed for reference. The action difference is 0.5 × MSE. Delta cannot identify a term added in common to every observation.','',
           '|Task|Seed|Representation|Position|Reward|Cost|Absolute action|Action difference|Coordinate|KL|','|'+'---|'*10]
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
