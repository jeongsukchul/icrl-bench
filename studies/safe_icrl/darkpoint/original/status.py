from spec import *
from report import publish
from datetime import datetime,timedelta
def create():
    text=['# DarkPoint 진행 현황','',
          time.strftime('%Y-%m-%d %H:%M KST')+' · 로컬에 도착한 파일 기준. 원격 반영에 약 1분 걸린다. 완료 수는 두 분할이 모두 저장된 학습 시드 수다.',
          '','[연구 원칙](../../../../research/RESEARCH_AGENDA.md) · [등록 계획](../../../../research/EXPERIMENT_REGISTRY.md) · [집계](results.md) · [모든 회차](episodes.md) · [E01 검증](e01.md) · [E06 첫 회차](first.md) · [학습량](training.csv) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
          '|대상|두 분할 완료|ID|OOD|','|---|---:|---|---|']
    all_done=True
    for tag,name,n in [('goal','E01 목표',5),('raw','E01 목표와 위험물',5),('adapt','E02 정책 보정',3),('baseline','E03 기준 정책',3),('reference','E04 공통 기준',3),('student_goal','E04 목표 Student',3),('student_raw','E04 목표와 위험물 Student',3),('inference','E05 추정기',5),('first','E06 입력 진단',5)]:
        ids={}
        for sp in SPLITS:
            ids[sp]=[s for s in range(42,42+n) if ((ROOT/'first'/str(s) if tag=='first' else OUT/f'{tag}_{s}')/f'{sp}.npz').exists()]
        count=len(set(ids['ID'])&set(ids['OOD']))
        all_done &= (count==n)
        text.append(f'|{name}|{count}/{n}|'+ '|'.join(', '.join(map(str,ids[sp])) or '—' for sp in SPLITS)+'|')
    text+=['','## E04 훈련','',
           '총 30M에 Teacher와 자료 수집 전이를 포함한다. 예상 시각은 최근 최대 25라운드의 속도를 적용한 학습 완료 예상이며 평가 시간은 별도다.',
           '','|대상|Student 전이|업데이트|초당 전이|학습 완료 예상 KST|','|---|---:|---:|---:|---|']
    for s in range(42,45):
        for tag in ('goal','raw'):
            job=f'{tag}_s{s}'
            d=ROOT/'bw/training'/job
            f=d/'metrics.jsonl'
            if not f.exists() or not (d/'config.json').exists():
                text.append(f'|{job}|—|—|—|대기|'); continue
            r=[json.loads(x) for x in f.read_bytes().splitlines(True) if x.endswith(b'\n') and b'"stage": "training"' in x]
            if len(r)<2:
                text.append(f'|{job}|—|—|—|초기화|');continue
            a,b=r[-25:][0],r[-1];cap=read(d/'config.json')['student_transitions']
            speed=(b['steps']-a['steps'])/max(1,b['seconds']-a['seconds'])
            last=datetime.fromtimestamp(f.stat().st_mtime)
            eta=(last+timedelta(seconds=(cap-b['steps'])/max(1,speed))).strftime('%m-%d %H:%M')
            if (d/'complete.json').exists():eta='완료'
            elif (datetime.now()-last)>timedelta(minutes=6):eta='로그 지연 확인 필요'
            text.append(f"|{job}|{b['steps']:,} / {cap:,}|{b['updates']:,}|{speed:,.0f}|{eta}|")
    text+=['','## E05 훈련','','각 추정기는 8,014,774개 유효 전이를 재사용하며 업데이트는 813회다. [44번 시드 재시도](../../../../research/NEGATIVE_RESULTS.md) · [배치 검산](fit_batches.csv)','']
    for s in range(42,47):
        p=OUT/f'inference_{s}'/'progress.json'
        done=[k for k,v in read(p).items() if v['updates']==813 and v['sampled_transitions']==8014774] if p.exists() else []
        text.append(f"- {s} · {len(done)}/4 · "+(', '.join(done) or '아직 완료된 모델 없음'))
    publish('status.md','\n'.join(text))
    return all_done
if __name__=='__main__':
    import sys
    for _ in range(1080 if '--watch' in sys.argv else 1):
        if create() or '--watch' not in sys.argv:break
        time.sleep(60)
