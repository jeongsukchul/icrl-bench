"""One CPU queue for Push, one V100 per remaining seed, no duplicate work."""
import time, subprocess, fcntl, shutil, os
from pathlib import Path
from feedback_spec import *
P=Path(__file__).resolve().parent
LOG=ROOT/'logs'
order=[102,104,107,108,109,103,105,106,110,111]


def state(i,s):
    if done(i,s):return 'done'
    if i==112:
        last=[sorted(LOG.glob(f'E112-{s}-{k}-*.log')) for k in EST]
        if any(x and x[-1].with_suffix('.rc').exists() and x[-1].with_suffix('.rc').read_text().strip()!='0' for x in last):return 'failed'
        return 'running' if any(last) else 'queued'
    logs=sorted(LOG.glob(f'E{i}-{s}-*.pid'))
    if logs:
        p=logs[-1]
        if not p.with_suffix('.rc').exists():
            if Path('/proc',p.read_text().strip()).exists() or time.time()-p.stat().st_mtime<30:
                return 'running'
            return 'failed'
        if p.with_suffix('.rc').read_text().strip()!='8':return 'failed'
    return 'queued'


def tick():
    states={(i,s):state(i,s) for s in SEEDS for i in order+[112]}
    lines=['# E102–112 · Collection and distillation with estimates',time.strftime('%F %T %Z'),'',
        '|ID|Task|42|43|44|New evaluation arrays|Report|','|---|---|---|---|---|---|---|']
    for i,e in ENV.items():
        fs=[path(i,s,m,sp) for s in SEEDS for m in NEW for sp in SPLITS]
        counts=f'{sum(f.exists() for f in fs)}/{len(fs)}'
        report=f'[complete](E{i}.md)' if (ROOT/f'reports/E{i}.md').exists() else 'waiting'
        lines.append(f'|E{i}|{TASKS[e][0]}|'+''.join(f'{states[i,s]}|' for s in SEEDS)+counts+'|'+report+'|')
    for (i,s),v in states.items():
        if v in ('running','failed'):
            for k in (EST if i==112 else ('',)):
                logs=sorted(LOG.glob(f'E{i}-{s}-{k}*.log'))
                if logs:lines.append(f'\n- [{v} E{i} s{s} {k}](../logs/{logs[-1].name})')
    p=ROOT/'reports/FEEDBACK_STATUS.md'
    p.with_suffix('.tmp').write_text('\n'.join(lines)+'\n')
    p.with_suffix('.tmp').replace(p)
    if all(v=='done' for v in states.values()):
        return all((ROOT/f'reports/E{i}.md').exists() for i in ENV)
    if shutil.disk_usage(ROOT).free<8*1024**3:return
    todo=[pair for pair,v in states.items() if v=='queued' and pair[0]!=112 and
          (ROOT/f'reports/E{PARENTS[pair[0]]}.md').exists() and
          (pair[1]==42 or states[pair[0],42] not in ('failed','queued'))]
    for row in subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used','--format=csv,noheader,nounits'],text=True).splitlines():
        device,name,mem=row.split(', ')
        if not todo:break
        if device not in list('0124567') or 'V100' not in name or int(mem)>=128:continue
        i,s=todo.pop(0)
        guard(i)
        subprocess.run(['bash',str(P/'commit_launch.sh'),device,f'E{i}-{s}','feedback_run.py',str(i)],check=True)
        time.sleep(.35)


if __name__=='__main__':
    lock=(LOG/'feedback-queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            if tick():break
        except (SystemExit,subprocess.CalledProcessError) as exc:note('paused',exc)
        time.sleep(12)
