"""E31. Validate links to the six estimators before comparing paired returns."""
import hashlib
import json
from pathlib import Path

import numpy as np

from common import ROOT, REPO, SPLITS, write
from results import LINK, csvout

SEEDS=(42,43,44)
NAMES=['GBase','FBase','GAlign','FAlign','GNCE','FNCE']
ARMS={'Base':'','Align':'cosine','NCE':'infonce'}
PRIMARY=[(a,a[0]+'Base') for a in NAMES[2:]]
PAIRS=PRIMARY+[('GNCE','GAlign'),('FNCE','FAlign')]+[
    ('F'+a,'G'+a) for a in ARMS]+[('ΔFAlign','ΔGAlign'),('ΔFNCE','ΔGNCE')]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verdict(find,m,base):
    row=find(m,base)
    yes=(row['mean']>=.5 and all(row[f's{s}']>0 for s in SEEDS)
         and all(find(m,base,t)['mean']<=0 for t in ('C','V_pp'))
         and find(m,base,'R','ID')['mean']>=-.5)
    if yes:return '재현 후보'
    if row['high']<.5:return '등록 +0.5 기각'
    return '보류'


def audit(d):
    checks={}
    probe_rows=[]
    times=[]
    train_maps=set()
    def key(v):
        a=np.asarray(v,dtype='<f4').reshape(9,2)
        return (a[0].tobytes(),*sorted(row.tobytes() for row in a[1:]))
    with np.load(REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz') as archive:
        train_maps.update(map(key,archive['layout']))
    assert len(train_maps)==812
    parts=read(ROOT.parent/'transfer_interventions_1217/estimator/inputs/split.json')
    layouts={}
    for s in SEEDS:
        tr=REPO/f'runs/darkpoint_order_1216/raw_s{s}/teacher'
        for file in (tr/'scenarios').glob('*.json'):
            train_maps.update(map(key,read(file)['layout']))
        reg=ROOT/f'models/E31-{s}'
        probe=read(reg/'probe.json')
        assert probe['train']==parts['train'][:128] and probe['test']==parts['test']
        hs=[digest(tr/'policy.msgpack')]
        labels=read(reg/'labels.json')
        assert hs[0]==labels['alignment']['teacher']==read(tr/'fit.json')['sha256']
        checks[str(s)]={'labels':digest(reg/'labels.json'),'probe':digest(reg/'probe.json')}
        for m in NAMES:
            variant=ARMS[m[1:]]
            base=reg/variant if variant else ROOT/f'models/E30-{s}'
            h=base/'models'/('fm' if m[0]=='F' else 'gaussian')
            fit=read(h/'fit.json')
            assert fit['completed'] and fit['updates']==(814 if s==44 else 813)
            assert fit['sampled_transitions']==8014774 and fit['new_simulator_steps']==0
            assert fit['archive_sha256']==labels['sha256'] and fit['teacher_sha256']==labels['teacher_sha256']
            entry=probe['results'][m]
            assert entry['sha256']==fit['sha256']==digest(h/'model.msgpack')
            hs.append(entry['sha256'])
            assert [v['prefix_pct'] for v in entry['measurements']]==[25,50,75,100]
            rows=[json.loads(x) for x in (h/'metrics.jsonl').read_text().splitlines()]
            rows=[x for x in rows if x['stage']=='fit']
            assert rows[-1]['updates']==fit['updates']
            diag=dict(energy=fit['test']['energy'],fit_seconds=fit['seconds'])
            if variant:
                assert fit['history_alignment']['kind']==variant
                assert fit['projection_sha256']==digest(h/'projection.msgpack')
                counts=np.diff([0]+[r['updates'] for r in rows])
                diag.update(clip_pct=100*float(np.average([r['clip_rate'] for r in rows],weights=counts)),
                            final_p=rows[-1]['positive_probability'],final_cos=rows[-1]['positive_cosine'],
                            final_batch_top1=rows[-1]['batch_top1'])
            else:diag.update(clip_pct='',final_p='',final_cos='',final_batch_top1='')
            for row in entry['measurements']:
                assert np.isfinite(list(row.values())).all()
                probe_rows.append(dict(seed=s,method=m,**row,**diag))
        assert len(set(hs))==7
        checks[str(s)]['frozen_teacher_then_estimators']=hs
        for sp in SPLITS:
            with np.load(ROOT/f'raw/E31-{s}-{sp}.npz') as z:
                assert list(z['methods'])==NAMES and list(z['hashes'])==hs
                assert z['proposal'].shape==(6,256,20,18) and np.isfinite(z['proposal']).all()
                assert z['budget'].shape==(256,) and np.isfinite(z['budget']).all()
                assert ((z['reward']==0)|(z['reward']==1)).all()
                assert len(z['seconds'])==6
                layouts[sp]=set(map(key,z['layout']))
                for m,t,n in zip(NAMES,z['seconds'],z['length']):
                    times.append(dict(split=sp,seed=s,method=m,seconds=float(t),steps=int(n.sum())))
    assert all(len(x)==256 and not train_maps.intersection(x) for x in layouts.values())
    assert not layouts['ID'].intersection(layouts['OOD'])
    write(d/'audit.json',checks=checks,distinct_archive_and_teacher_maps=len(train_maps),
          evaluation_overlap=0,methods=NAMES)
    csvout(d/'diagnostics.csv',probe_rows)
    csvout(d/'duration.csv',times)
    return probe_rows


def decision(find,add,d):
    rows=audit(d)
    labels=[]
    add('## 사전 지정한 네 비교','',
        '같은 추정기의 기본 모델에 비해 OOD 누적 Return 평균이 0.5 이상 늘고 세 시드 모두 양수이며 OOD 평균 Cost와 회차 위반율이 늘지 않고 ID 손실이 0.5 이내일 때 재현 후보로 둔다. OOD Return 차이의 95% 상한이 0.5 미만일 때는 그 크기의 개선만 기각한다.','',
        '|대조|Δ ID Return|Δ OOD Return [95%]|Δ OOD 평균 Cost|Δ OOD 위반율 %p|판정|',
        '|---|---:|---:|---:|---:|---|')
    for m,b in PRIMARY:
        status=verdict(find,m,b)
        labels.append(m+' '+status)
        r=find(m,b)
        add(f"|{m} − {b}|{find(m,b,'R','ID')['mean']:+.3f}|{r['mean']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]|{find(m,b,'C')['mean']:+.3f}|{find(m,b,'V_pp')['mean']:+.3f}|{status}|")
    add('','ΔF와 ΔG는 같은 보조 항을 더한 뒤 각 기본 모델 대비 달라진 양이다. 개선 차이는 탐색적이다. 표적을 섞어 재학습하는 대조는 없고 보조 항은 전체 그래디언트의 크기와 클리핑 빈도에도 영향을 줄 수 있다.','',
        '## 저장된 이력으로 지도 구분','',
        '모든 모델에서 학습용 투영층을 버리고 64차원 이력에 동일한 ridge 회귀를 적용했다. 저장된 과제 128개로 적합한 뒤 별도 82개 중 정답 Teacher 임베딩을 1순위로 고른 비율이다. 무작위 기준은 1.22%다. Energy는 전체 지도 추정 오차로 낮을수록 좋다. Clip은 학습 중 전체 기울기 norm이 1을 초과한 업데이트의 비율이다. 대조군에서 기록하지 않은 값은 —로 표시했다.','',
        '|방법|25%|50%|75%|100%|마지막 cosine|Energy|Clip|',
        '|---|---:|---:|---:|---:|---:|---:|---:|')
    for m in NAMES:
        def mean(field,q=100):
            return np.mean([r[field] for r in rows if r['method']==m and r['prefix_pct']==q])
        values='|'.join(f"{mean('top1_pct',q):.2f}%" for q in (25,50,75,100))
        clip='—' if m.endswith('Base') else f"{mean('clip_pct'):.2f}%"
        add(f"|{m}|{values}|{mean('cosine'):.3f}|{mean('energy'):.4f}|{clip}|")
    add('','[오프라인 진단](E31/diagnostics.csv) · [지도·해시 검증](E31/audit.json) · [평가 시간](E31/duration.csv) · [설계 검토](../checks/E31-design.md)','',
        '학습은 로컬 W&B에서 job_type=train으로 분리해 기록했다. gaussian 또는 fm 아래의 main_loss, auxiliary_loss, positive_cosine, positive_probability, clip_rate를 각 추정기의 updates 또는 sampled_transitions 축에서 비교한다. Base는 E30의 기존 가중치를 사용한다.','')
    for m in NAMES[2:]:
        add(f"- {m} "+' · '.join(f'[s{s}]({LINK}/runs/fam1218e31train{m.lower()}s{s})' for s in SEEDS))
    add('')
    return ' · '.join(labels)


def full_curves(logs,d):
    """Readable per-episode and prefix metrics, preserving the seed-level CSV."""
    lines=['# E31 · 20회 적응 곡선','',
           '평가 시드 2026122431. 학습 시드 42·43·44에 같은 ID 256개, OOD 256개를 사용했다. K=20, H=75, 회차 사이 이력을 유지한다. 위반율은 매 회차의 비용이 그 회차의 예산을 넘은 비율이다. 누적 위반율의 분모는 완료된 회차 수다.','',
           '[시드별 원자료 표](curves.csv) · [최종 판정](../E31.md)','']
    for sp in SPLITS:
        lines.extend([f'## {sp}',''])
        for m in NAMES:
            lines.extend([f'### {m}','',
                '|회차|Return|Cost|위반율|누적 Return|누적 Cost|누적 평균 Cost|누적 회차 위반율|',
                '|---:|---:|---:|---:|---:|---:|---:|---:|'])
            for k in range(1,21):
                rows=[r for r in logs if r['split']==sp and r['method']==m and r['episode']==k]
                assert [r['seed'] for r in rows]==list(SEEDS)
                def avg(key):return np.mean([row[key] for row in rows])
                lines.append(f"|{k}|{avg('return'):.4f}|{avg('cost'):.4f}|{avg('violation'):.3f}%|"
                             f"{avg('cumulative_return'):.4f}|{avg('cumulative_cost'):.4f}|"
                             f"{avg('mean_cost'):.4f}|{avg('cumulative_violation'):.3f}%|")
            lines.append('')
    (d/'episodes.md').write_text('\n'.join(lines)+'\n')
