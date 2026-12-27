"""Match E210 against E190 on the same held-out maps and slip realizations."""
import fcntl
from lake_replay import source,read
from parity_spec import *
from results import curves
import numpy as np

def references(anchors,add,per,fmt,main):
    from parity_finish import validate
    hashes=read(out(190)/'check.json')['sha256']
    for m in METHODS:
        group=[]
        label='Fixed'+m if m in METHODS[2:] else m
        for s in SEEDS:
            _,arr=validate(190,m,s,anchors)
            group.append(arr)
            assert read(modeldir(190,s)/(m+'.coverage'))['assignment']==source(s)['assignment']
            for sp in splits(190):
                f=raw(190,s,m,sp)
                assert digest(f)==hashes[f.name]
                per.append(f'|{sp}|{label}|{s}|'+fmt(curves(arr[sp]),main)+'|')
        for sp in splits(190):add(sp,label,[z[sp] for z in group])
    write(out(210)/'proof.json',collectors={s:source(s) for s in SEEDS},reference_hashes=hashes)
    return True

def contrasts(compare,val,delta):
    for m in METHODS[2:]:
        compare(m+'−Fixed'+m,val(m)-val('Fixed'+m))
        if m!='Point':compare(m+'−Point',val(m)-val('Point'))
    fixed=np.mean([val('Fixed'+m) for m in METHODS[3:]],0)-val('FixedPoint')
    compare('분포 평균−Point의 이력 변경 전후 차이',delta-fixed)

def explain():
    return ('[E190](E190.md)의 Fixed 계열은 무작위 행동 이력으로 학습한 기존 네 추정기다. DPT와 ASTEROID도 E190에서 가져왔다. '
            'E210은 ASTEROID의 첫 단계 시연과 이후 9개 단계 Student 이력을 시드별로 복원해 네 방법이 공유했다. '
            '원본 이력 파일은 없어 직접 대조할 수 없었다. 세 시드의 모델 SHA256, 단계별 손실·수집량, 배치 해시 일치를 검산했다. '
            '[복원 검산](E210/proof.json) · 지도 변경은 Map, 행동 무효화는 Slip, 둘을 함께 적용한 조건은 OOD다. '
            '이력 교체 시 질의 상태와 전문가 라벨도 달라진다. 각 정책은 평가 때 자체 행동으로 이력을 쌓는다. '
            '정답 최단 경로는 추정기 훈련에만 쓰인다. 분포 평균은 세 방법의 누적 Return 평균이다. 기존 평가 지도를 재사용했다.')

if __name__=='__main__':
    from parity_finish import watch
    with (ROOT/'logs/E210-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch([210])
