"""Local progress only. No experiment submissions, metrics or verdicts."""
import time,os,re,fcntl,sys
from pathlib import Path
r=Path(__file__).resolve().parents[2]/'runs/track_a_1215/families_1218'
dest=r/'reports/E235'
models=r/'door/models'
logs=r/'logs'
def update():
    rows=['# E235 · Ambiguous Door', '', time.strftime('%Y-%m-%d %H:%M:%S KST')+' · 진행 상황. 독립 시행 수이며 성공률은 검산 후 게시한다.',
        '', '[사전 등록](registered.md) · [실행기 정정](amendment.md) · [연구 로그](../../../RESEARCH.log)', '',
        '모든 방법 [혼합 · 휴리스틱 포함]. [휴리스틱] 공통 접촉점 표면 보정·흡착·당김. [정답 참조] 대상 링크 및 관절 변위 기반 피드백.',
        '시드별 학습 라벨 수는 전문가 1024 → Student 1024 → Student 1024다. DPT는 첫 1024개만 공유하고 나머지 2048개는 별도 전문가 이력이다.',
        '', '|시드|전문가 블록|Student 1|Student 2|완료한 학습 모듈|','|---|---:|---:|---:|---:|']
    for s in (42,43,44):
        text=(logs/f'E235-door_student-{s}.log').read_text(errors='ignore')
        def n(b):
            v=re.findall(fr' {s} {b} [0-9]+ ([0-9]+) ',text)
            return 1024 if (models/f's{s}-{b}.npz').exists() else int(v[-1]) if v else 0
        count=sum('Round' not in f.name for f in models.glob(f's{s}-*.pt'))
        rows.append(f'|{s}|{sum(n(b) for b in ("shared0","demo1","demo2"))}/3072|{n("student1")}/1024|{n("student2")}/1024|{count}/9|')
    rows+=['','|방법|ID 시행|OOD 시행|','|---|---:|---:|']
    files=list((r/'raw/E235').glob('*.json'))
    for name in ('SCOUT0','SCOUT1','SCOUT5','DPT','ASTEROID','DPTReplay','Point','Gaussian','GMM4','FM','FMVerify'):
        m=1 if name.startswith('SCOUT') else 3
        ids=[int(f.stem.split('-')[-1]) for f in files if f.stem.split('-')[0]==name]
        rows.append(f'|{name}|{sum(i<60 for i in ids)}/{60*m}|{sum(i>=60 for i in ids)}/{170*m}|')
    complete=(r/'reports/E235.md').exists()
    problems=[p.name for p in logs.glob('E235-*.log') if 'Traceback (most recent call last)' in p.read_text(errors='ignore')]
    if problems:rows+=['','오류 기록 확인 필요 '+', '.join(problems)]
    if complete:rows+=['','[완료 보고서](../E235.md)']
    temp=dest/'status.part'
    temp.write_text('\n'.join(rows)+'\n')
    temp.replace(dest/'status.md')
    stamp=time.strftime('%Y-%m-%d %H:%M:%S KST')+f' | E235 {len(files)}/6210 physical trials stored, completed report={complete}, log errors={problems}'
    print(stamp,flush=True)
    with (r.parent/'RESEARCH.log').open('a') as f:print(stamp,file=f)
    return complete
if __name__=='__main__':
    with (logs/'E235-status.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(360):
            if update() or len(sys.argv)>1:break
            time.sleep(60)
