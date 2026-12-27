"""Local progress only. No experiment submissions, metrics or verdicts."""
import time,os,re,fcntl,sys
from pathlib import Path
r=Path(__file__).resolve().parents[2]/'runs/track_a_1215/families_1218'
dest=r/'reports/E235'
models=r/'door/models'
logs=r/'logs'
def update():
    rows=['# E235 · Ambiguous Door', '', time.strftime('%Y-%m-%d %H:%M:%S KST')+' · Progress. Counts are independent trials, and success rates are posted after checks.',
        '', '[Pre-registration](registered.md) · [Executor correction](amendment.md) · [Research log](../../../RESEARCH.log)', '',
        'All methods [mixed · includes heuristic]. [heuristic] Common contact-point surface correction, suction and pull. [ground-truth reference] Feedback based on the target link and joint displacement.',
        'The number of training labels per seed is expert 1024 → Student 1024 → Student 1024. DPT shares only the first 1024 and the remaining 2048 are a separate expert history.',
        '', '|Seed|Expert block|Student 1|Student 2|Training modules completed|','|---|---:|---:|---:|---:|']
    for s in (42,43,44):
        text=(logs/f'E235-door_student-{s}.log').read_text(errors='ignore')
        def n(b):
            v=re.findall(fr' {s} {b} [0-9]+ ([0-9]+) ',text)
            return 1024 if (models/f's{s}-{b}.npz').exists() else int(v[-1]) if v else 0
        count=sum('Round' not in f.name for f in models.glob(f's{s}-*.pt'))
        rows.append(f'|{s}|{sum(n(b) for b in ("shared0","demo1","demo2"))}/3072|{n("student1")}/1024|{n("student2")}/1024|{count}/9|')
    rows+=['','|Method|ID trials|OOD trials|','|---|---:|---:|']
    files=list((r/'raw/E235').glob('*.json'))
    for name in ('SCOUT0','SCOUT1','SCOUT5','DPT','ASTEROID','DPTReplay','Point','Gaussian','GMM4','FM','FMVerify'):
        m=1 if name.startswith('SCOUT') else 3
        ids=[int(f.stem.split('-')[-1]) for f in files if f.stem.split('-')[0]==name]
        rows.append(f'|{name}|{sum(i<60 for i in ids)}/{60*m}|{sum(i>=60 for i in ids)}/{170*m}|')
    complete=(r/'reports/E235.md').exists()
    problems=[p.name for p in logs.glob('E235-*.log') if 'Traceback (most recent call last)' in p.read_text(errors='ignore')]
    if problems:rows+=['','Error records need checking '+', '.join(problems)]
    if complete:rows+=['','[Completion report](../E235.md)']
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
