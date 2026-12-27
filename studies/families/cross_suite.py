"""Immutable schedule for transfer of the E211 donor crossover."""
import json
from itertools import product
from parity_spec import (METHODS, REPO, ROOT, SEEDS, TASK, check, digest,
                         modeldir, out, plan_for, raw, write, evaluation_seed)
from cross_success import A, SPLITS
import numpy as np

def original(e,s,m,sp):
    path=raw(e,s,m,sp)
    assert digest(path)==json.loads((out(e)/"check.json").read_text())["sha256"][path.name]
    with np.load(path) as f:x=dict(f)
    assert x["eval_seed"]==evaluation_seed(178 if e==202 else e) and x["seed"]==s and x["method"]==m and x["split"]==sp
    return x

BASES=dict(enumerate((177,178,179,180,181,185,190,191,192,193,194),212))
PLAN=REPO/'research/protocols/20261221_cross_suite.md'
CASES=list(product(METHODS,METHODS,SEEDS))
EXPERT={
177:'[훈련 전용 정답 참조] 알려진 규칙과 남은 재고에 대한 계획 전문가. 공개 슬롯 유효성 제약을 적용했다. [휴리스틱] +15 제출을 회차 성공으로 정의했다.',
178:'[훈련 전용 정답 참조] 목표와 위험 8개를 아는 고정 Teacher. 공개 센서와 예산만 사용한다.',
179:'[훈련 전용 정답 참조] 전체 지도를 아는 고정 Teacher. 목표 절댓값과 위험 8개 좌표도 공통 공개한다.',
180:'[휴리스틱] 훈련 시 순서와 목표를 아는 PD 전문가를 사용했다. 평가 성공은 모든 목표 완주다.',
190:'[훈련 전용 정답 참조] 지도를 아는 최단 경로 전문가.',
191:'[훈련 전용 정답 참조] 기존 PPO Teacher가 숨은 규칙을 이용했다. 별도 분할 전에 학습된 모델이다.',
192:'[휴리스틱] 훈련 전문가는 목표를 향해 y축부터 맞춘다.',
193:'[휴리스틱] 훈련용 SawyerPushV3Policy가 정답 목표를 사용했다. [정답 참조] 평가 전환기는 환경의 info.success를 보며 Student 입력에 추가하지 않는다.',
194:'[휴리스틱] 훈련 전문가는 목표 반경 안에서 멈추고 밖에서 목표와 내적이 가장 큰 방향을 택한다. [휴리스틱] 학습 라벨 시점 중복을 보정했다.'}
EXPERT[181]=EXPERT[185]=EXPERT[180]


def label(i):
    name,n,k,h,*_=TASK[BASES[i]]
    return f'{name} H{h} cross success'


def cell(i,s,d,m,sp):
    return raw(i,s,d+'To'+m,sp)


def models(e):
    return {f'{s}/{m}':digest(modeldir(e,s)/(m+'.msgpack')) for s in SEEDS for m in METHODS}


def register():
    for i,e in BASES.items():
        d=out(i)
        d.mkdir()
        name,n,k,h,*_=TASK[e]
        (d/'registered.md').write_bytes(PLAN.read_bytes())
        write(d/'manifest.json',experiment_id=f'E{i}',comparison_suite=label(i),comparison_variable='donor x recipient',
              task=name,reference=e,baseline=A,methods=METHODS,donors=METHODS,seeds=SEEDS,attempt=1,protocol=digest(PLAN),
              eval_seed=evaluation_seed(e),trials_per_split=n,K=k,H=h,retained_history=True,splits=SPLITS,
              primary='OOD ASTEROID-FM first follow-up success donor interaction pp',threshold=5,expected_split_files=216,
              updates=0,labels=0,training_budget='frozen',tags=['paired-eval','donor-crossover','heuristic-switch','frozen',name],
              template='verdict, full curves, paired comparisons, safety, overlap and W&B',
              trigger='suite_report.py after 216 split files and hash checks',expert=EXPERT[e])
        with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
            f.write(f'\n- E{i} {label(i)} · E{e} 기준 · [설계](protocols/{PLAN.name}) · [등록](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · 42–44 · 평가 {evaluation_seed(e)} · K{k} H{h} · 동결\n')


def guard(i):
    e=BASES[i]
    check(e)
    cfg=json.loads((out(i)/'manifest.json').read_text())
    assert digest(PLAN)==digest(out(i)/'registered.md')==cfg['protocol']
    assert cfg['reference']==e
    return cfg


def prepare(i):
    e=BASES[i]
    cfg=guard(i)
    dest=out(i)/'weights.json'
    if dest.exists():return True
    if not (ROOT/f'reports/E{e}.md').exists():return False
    for s,m,sp in product(SEEDS,METHODS,SPLITS):
        x=original(e,s,m,sp)
        assert x['success'].shape==(cfg['trials_per_split'],cfg['K'])
        assert x['protocol']==digest(plan_for(e))
    weights=models(e)
    for s,m in product(SEEDS,METHODS):
        c=json.loads((modeldir(e,s)/(m+'.json')).read_text())
        assert c['sha']==weights[f'{s}/{m}'] and c['protocol']==digest(plan_for(e))
    write(dest,**weights)
    return True


if __name__=='__main__':
    register()
    for i in BASES:print(i,prepare(i))
