"""E195 paired source and estimator comparisons on the original Alchemy worlds."""
import fcntl,json
import numpy as np
from parity_spec import *
from replay195 import verify
from results import curves

def references(anchors,add,per,fmt,main):
    from parity_finish import validate
    source=json.loads((out(177)/'check.json').read_text())['sha256']
    for m in methods(177):
        group=[]
        label='Fixed'+m if m in methods(195) else m
        for s in SEEDS:
            entry,arr=validate(177,m,s,anchors)
            group.append(arr)
            for sp in splits(177):
                file=raw(177,s,m,sp)
                assert digest(file)==source[file.name]
                per.append(f'|{sp}|{label}|{s}|'+fmt(curves(arr[sp]),main)+'|')
        for sp in splits(177):add(sp,label,[g[sp] for g in group])
    count=0;different=0;actions=0
    for s in SEEDS:
        verify(s)
        for sp in splits(195):
            with np.load(raw(177,s,'FMReplay',sp)) as old,np.load(raw(195,s,'FM',sp)) as new:
                different+=int(np.count_nonzero(old['reward']!=new['reward']))
                actions+=int(np.count_nonzero(old['action']!=new['action']))
                count+=old['reward'].size
    write(out(195)/'reproduction.json',episodes=count,changed_returns=different,changed_actions=actions)
    return different==0

def contrasts(compare,val,delta):
    for m in methods(195):
        compare(m+'−Fixed'+m,val(m)-val('Fixed'+m))
        if m!='Point':compare(m+'−Point',val(m)-val('Point'))
    fixed=np.mean([val('Fixed'+m) for m in methods(195)[1:]],0)-val('FixedPoint')
    compare('분포 평균−Point의 이력 변경 전후 차이',delta-fixed)
    compare('FM−이전 FMReplay',val('FM')-val('FMReplay'))

def explain():
    path=out(195)/'reproduction.json'
    gate=json.loads(path.read_text())
    return ('네 모델은 시드별로 같은 ASTEROID 방문 이력 70,400전이와 같은 행동 라벨로 처음부터 학습했다. '
            '평가 때는 각자 행동해 이력을 갱신한다. [E177](E177.md)의 DPT, ASTEROID, DPTAux, Fixed 계열과 FMReplay는 동일 과제의 기존 참조값이다. '
            'Fixed는 고정 무작위 행동 이력이다. OOD는 bottleneck3이며 성공은 회차 중 +15 돌 한 개 이상 제출이다. '
            f"FM 재현 검산에서 {gate['episodes']}회차 중 Return 불일치 {gate['changed_returns']}회, 개별 행동 불일치 {gate['changed_actions']}건. "
            '같은 평가 과제를 재사용하여 독립 재현으로 해석할 수 없다.')

if __name__=='__main__':
    from parity_finish import watch
    with (ROOT/'logs/E195-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch([195])
