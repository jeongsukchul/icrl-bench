"""Regenerate the local review on completed evidence. Writes no training inputs."""
import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import time
import traceback
from pathlib import Path
from zoneinfo import ZoneInfo
from evidence import (ROOT, REPORT, METHODS, SPLITS, read_all, screen, write, save_csv, sha,
                      np, json, YES, NO, WAIT, MIX)
from cross_report import analyze
from decompose import explore
from deliver import render
import sys
import subprocess

def kst():
    return datetime.now(ZoneInfo('Asia/Seoul'))


def describe(rows,train):
    groups=defaultdict(list)
    for r in rows:
        groups[r['split'],r['estimator']].append(r)
    result=[]; summary=[]; losses=[]
    for sp in SPLITS:
        result+=['## '+sp,'','|방법|첫 MSE|16–20회 MSE|감소율|첫 R / C / V|16–20회 R / C / V|',
                 '|---|---:|---:|---:|---:|---:|']
        corr=[]
        for label in METHODS:
            records=groups[sp,label]
            def value(k,name):
                x=[r[name] for r in records if k(r['k']) and r[name] is not None]
                return np.mean(x) if x else np.nan
            def rcv(select):
                return ' / '.join(f'{value(select,n):.3f}' for n in ['R','C','V'])+'%'
            start=lambda k:k==1
            late=lambda k:k>=16
            a,b=value(start,'mse'),value(late,'mse')
            result.append(f'|{label}|{a:.4f}|{b:.4f}|{100*(1-b/a):.1f}%|{rcv(start)}|{rcv(late)}|')
            corr.append('|'+label+'|'+'|'.join(f'{value(late,k):.4f}' for k in ['seen_rate','mse_seen','mse_unseen','corr_R','corr_C','corr_V'])+'|')
            for i in range(1,21):
                summary.append(dict(split=sp,method=label,k=i,**{k:value(lambda t:t==i,k) for k in ('mse','seen_rate','R','C','V')}))
        result+=['','|후반부|이전 도달 비율|도달 이력 있음 MSE|없음 MSE|오차와 R 상관|오차와 C 상관|오차와 V 상관|',
                 '|---|---:|---:|---:|---:|---:|---:|',*corr,'']
    result+=['## 학습 진단','','|추정기|첫 손실|최종 손실|검증 energy 첫 / 최종|최종 test energy|',
             '|---|---:|---:|---:|---:|']
    for label in METHODS:
        t=[r for r in train if r['method']==label]
        def mean(k,idx):
            return np.mean([r[k] for r in t if r['epoch']==idx and r[k] is not None])
        result.append(f"|{label}|{mean('train_loss',1):.4f}|{mean('train_loss',11):.4f}|{mean('validation_energy',1):.4f} / {mean('validation_energy',11):.4f}|{mean('test_energy',11):.4f}|")
    save_csv('e05_curve.csv',summary)
    write("e05.md",'\n'.join(['# E05 사후 탐색','',
        '평가 2026121911, 학습 42–46, ID와 OOD 각 256과제, K=20, H=75. 회차 간 이력을 유지한다. 첫 회차 및 16–20회차의 R, C, V는 회차당 값이며 V의 단위는 %다. 각 방법은 자신이 만든 이력을 받는다. 실제 행동에 사용한 한 표본의 32차원 MSE이며 추론 분산은 [동일 이력 분석](matched.md)에서 분리한다.',
        '','[회차별 원자료 재집계](episodes.csv) · [추정 오차와 성능](e05_by_seed.csv) · [학습 이력](learning.csv) · [전체 적응 곡선](../reports/episodes.md)','',
        '도달 여부는 해당 회차 시작 전에 한 번이라도 목표에 도달했는지를 나타낸다. 상관은 같은 시드와 회차 안에서 과제별로 계산한 Pearson 계수의 단순 평균이다. 집단 크기가 다르며 도달 여부가 행동에 의존하므로 인과 효과로 해석할 수 없다.','',
        *result,'','모델별 손실의 절대 크기는 직접 비교하지 않는다. 11번째 에포크는 전이 수에 맞춰 자른 마지막 배치들을 포함한다. E05 검증은 첫 회차와 최종 시점 두 번이므로 수렴을 판정하기 어렵다.']))

def run():
    data,rows,train=read_all()
    verdicts,pairs=screen(data)
    describe(rows,train)
    cross=analyze()
    matched_ready = all(len(v['complete']) == 5 for v in cross.values())
    if matched_ready:
        explore()
    now=kst()
    student_files = sorted(f"{name.split('.')[0]}/{seed}/{sp}" for (sp,name),runs in data.items()
                           if name.startswith('student_') and name.endswith('.sample8') for seed in runs)
    status={'rules':verdicts,'matched':cross,'student_files':student_files}
    old=REPORT/'state.json'
    prior=json.loads(old.read_text()) if old.exists() else {}
    changes=[f'{k} → {v}' for k,v in verdicts.items() if prior.get("rules",{}).get(k)!=v]
    for sp,v in cross.items():
        if prior.get("matched",{}).get(sp)!=v:
            changes.append(f"{sp} 동일 이력 검증 {len(v['complete'])}/5 · E07 {v['E07']} · E08 {v['E08']}")
    new = sorted(set(student_files) - set(prior.get('student_files',[])))
    lost = sorted(set(prior.get('student_files',[])) - set(student_files))
    changes.extend(f'최종 평가 검산 완료 · {item}' for item in new)
    changes.extend(f'이전 평가가 없어짐 · {item}' for item in lost)
    if changes:
        review="## "+now.strftime('%Y-%m-%d %H:%M KST')+"\n\n"+"\n".join('- '+c for c in changes)
        log=REPORT/'events.md'
        write('events.md',(log.read_text() if log.exists() else '# 판정 변경 기록\n')+'\n'+review+'\n')
    d4=verdicts["E04"]
    ready = all(len(data.get((sp,f"student_{tag}.sample8"),{}))==3
                for sp in SPLITS for tag in ("goal","raw"))
    next_steps = [
        "# 다음 검토 · E04", "",
        "6개 Student의 최종 ID·OOD 확보. 독립 검토 대기." if ready else "최종 평가 6쌍 대기 중. 학습 곡선으로 전달 여부를 판정하지 않는다.", "",
        "|학습 시드|goal ID|goal OOD|raw ID|raw OOD|","|---|---|---|---|---|"]
    for seed in range(42,45):
        cells=["완료" if seed in data.get((sp,f"student_{tag}.sample8"),{}) else "대기"
               for tag in ("goal","raw") for sp in SPLITS]
        next_steps.append(f"|{seed}|"+'|'.join(cells)+'|')
    next_steps.extend(["",f"규칙 판정 {d4} · {verdicts['E04_next']}", "",
        "1. [계획](../../../../research/protocols/20261217_student_eval.md)과 [시드별 회차](episodes.csv)에서 sample8 대조와 동일 과제, 예산, 총 전이량을 검산한다.",
        "2. [차이](contrasts.csv)의 모형별 부호와 ID 안전성, OOD 수익을 확인한다. episode는 보조 분석으로 유지한다.",
        "3. 동결 Teacher 결과와 방향이 다르면 정책의 이력 경로, Student의 z 사용 여부를 우선 검토한다. 같은 방향이면 낮은 추론 정확도와 정책 민감도를 분리한다.",
        "4. Fable에 프로토콜·원자료 요약·코드를 제공하고 지적 사항을 검산한다. 검토 전 자동 확장 금지. [판단 기록](../../../../research/DECISION_LOG.md)에 반례와 다음 행동을 남긴다."])
    write("queue.md",'\n'.join(next_steps))
    items=[f'# 연구 일지 · {now:%Y-%m-%d %H:%M} KST','',
          '[가설별 보고서](REPORTS.md) · [W&B 안내](../../../../research/WANDB.md) · [연구 통합](../../../../research/SYNTHESIS.md) · [상태 변경](events.md) · [등록 비교](contrasts.csv) · [E05 사후 분석](e05.md) · [E07·E08](matched.md) · [실행 현황](../reports/status.md)','',
          '자동 계산한 판정은 검토 자료다. 새 학습이나 논문 주장 변경은 독립 검토와 원자료 확인을 거친다.','',
          '## 검토된 근거와 등록된 판정','',
          f"- 재검증한 사실 · E01과 E06에서 ID의 첫 회차에 독립 목표보다 추정 표본을 쓴 정책의 위반율이 높았다. OOD에서는 시드별로 일관되지 않았다.",
          f"- 반증 범위 · 현재 813회 업데이트의 GMM4 우위는 {verdicts['E05_gmm4_vs_gmm1']}. 다봉성 일반에 대한 판정은 유보한다.",
          f"- 줄어든 불확실성 · E06 고정 잡음과 IID 위반율 차이의 구간이 ±5%p 이내인지는 ID {verdicts['E06_tape_equivalence_ID']}, OOD {verdicts['E06_tape_equivalence_OOD']}.",
          '- 예상과 다른 현상 · GMM4의 후기 표본 오차, FM의 ID·OOD 순위 역전, 목표 코드 투영의 초기와 후기 방향 차이를 추적한다.',
          f"- 중단 · E02 확대 판정은 {verdicts['E02_expand']}. 3개 시드 중 2개에서 위반율이 상승했다.",
          f"- 주장 범위 · E04는 {d4}. {verdicts['E04_next']}. 동결 Teacher의 관찰과 독립 Student의 증거는 따로 보고한다.",
          '- 연구자 결정 · E04 결과 검토 전 추가 Student 학습을 보류한다.' if len(data.get(('OOD','student_goal.sample8'),{}))<3 or len(data.get(('OOD','student_raw.sample8'),{}))<3 else '- 연구자 결정 · E04 전 시드의 ID·OOD와 독립 검토를 확인한 뒤 확대 여부를 결정한다.',
          '','## 판정표','','|비교|결과|','|---|---|']
    items.extend(f'|{k}|{v}|' for k,v in verdicts.items())
    for sp,v in cross.items():
        items.append(f"|{sp} E07 / E08 · {len(v['complete'])}/5|{v['E07']} / {v['E08']}|")
    items+=['','## 이번 갱신의 변화','']+(['- '+x for x in changes] if changes else ['직전 집계 이후 판정 변화가 없다. 변경 시각은 상태 변경 기록에 보존한다.'])
    if matched_ready:
        items.extend(['','## 12월 17일에 확인한 사후 탐색 결과','',
                      '동일 이력에서 FM의 OOD 분포 점수는 개선됐으나 평균 표본 오차 우위는 사라졌다. GMM4는 정답과 가까운 성분에 준 가중치가 작았다. 5개 시드의 이질성과 대안 설명은 통합 문서에서 확인한다.'])
    log=REPORT/'events.md'
    daily=[v for v in log.read_text().split('## ') if v.startswith(now.strftime('%Y-%m-%d'))] if log.exists() else []
    items.extend(['','## 오늘 누적 변경',''] + (['### '+v for v in daily] or ['오늘 판정 또는 최종 평가 파일 변경이 없다.']))
    items.extend(['', '[E04 검토 대기열](queue.md) · [전 회차](episodes.csv)'])
    if matched_ready:
        items.extend(['', '[이력과 추정기 분해](decomposition.md) · [교차 평가 그림](matrix.png) · [적응 곡선](adaptation.png)'])
    write('today.md','\n'.join(items))
    # All links in the live daily document are relative to its directory.
    write(f'daily/{now:%Y-%m-%d}.md','\n'.join(items).replace('](','](../'))
    snapshot=sha(REPORT/'inputs.csv')
    for sp in SPLITS:
        for s in cross[sp]['complete']:
            snapshot+=' '+sha(ROOT/'matched'/str(s)/f'scores_{sp}.npz')
    write("state.json",json.dumps(dict(status,inputs=snapshot),ensure_ascii=False,indent=2))
    render(status)
    print(now.isoformat(),len(changes),'updates',cross,flush=True)

def fingerprint():
    files=[p for pat in ('out/*/ID.npz','out/*/OOD.npz','matched/*/*.npz','first/*/*.npz','reports/seeds.csv','bw/training/*/config.json') for p in ROOT.glob(pat)]
    return kst().date(), sorted((str(p),p.stat().st_mtime_ns) for p in files if p.is_file())

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--watch',action="store_true")
    arg.add_argument('--publish-local',action='store_true', help='Mirror verified results to loopback W&B')
    args=arg.parse_args()
    (REPORT/'daily').mkdir(exist_ok=True,parents=True)
    lock=(REPORT/'watch.lock').open('a')
    if args.watch:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prev=None
    publishing=None
    pending=False
    retry_at=0
    while True:
        try:
            state=fingerprint()
            if state!=prev:
                with (REPORT/'refresh.lock').open('a') as refresh:
                    fcntl.flock(refresh,fcntl.LOCK_EX)
                    run()
                prev=state
                pending=args.publish_local
                (REPORT/'error.txt').unlink(missing_ok=True)
            if publishing is not None and publishing.poll() is not None:
                if publishing.returncode:
                    pending=True
                    retry_at=time.time()+300
                    write("publish_error.txt","Local W&B pending. See logs/publish.log")
                else:
                    (REPORT/'publish_error.txt').unlink(missing_ok=True)
                    render(json.loads((REPORT/'state.json').read_text()))
                publishing=None
            if pending and publishing is None and time.time()>=retry_at:
                with (ROOT/'logs/publish.log').open('a') as log:
                    publishing=subprocess.Popen([sys.executable,str(Path(__file__).with_name('publish.py'))],
                                                stdout=log,stderr=subprocess.STDOUT)
                pending=False
        except Exception:
            write('error.txt',traceback.format_exc())
            if not args.watch:raise
            traceback.print_exc()
        if not args.watch or (REPORT/'STOP').exists():break
        time.sleep(15)
