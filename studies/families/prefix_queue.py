"""Serial per device, nonblocking per experiment, preserve failed attempts."""
from prefix_spec import *
import time,os,subprocess,fcntl,shutil
LOG=ROOT/'logs'
P=Path(__file__).parent
order=(81,80,82,84,83,85,86,87,88,89,90)
def tasks():
    for s in SEEDS:
        for i in range(8):
            for e in order:
                if i<len(bases(e)):yield e,s,bases(e)[i],f'E{e}-{100*(i+1)+s}'
def state(e,s,b,tag):
    if all(raw(e,s,b+c+v,sp).exists() for c in cases(e) for v in variants(e,b,c) for sp in SPLITS):return 'done'
    logs=sorted(LOG.glob(tag+'-*.pid'))
    if logs:
        p=logs[-1]
        if not p.with_suffix('.rc').exists():
            if (Path('/proc')/p.read_text().strip()).exists():return 'running'
            if time.time()-p.stat().st_mtime<30:return 'running'
            return 'failed'
        if p.with_suffix('.rc').read_text().strip()!='8':return 'failed'
    if not (out(e)/'tested').exists():return 'testing'
    if b.endswith('8') and not all(raw(e,s,b[:-1]+'1'+c,'OOD').exists() for c in cases(e)):return 'waiting'
    return 'queued'
def tick():
    jobs={j:state(*j) for j in tasks()}
    lines=['# P0 · P1 history-length comparison',time.strftime('%F %T %Z'),'','One job covers every history condition and the retention evaluation for one method and training seed.','',
        '|ID|Task|Evaluations saved|Running|Waiting·checking|Failed|Total jobs|','|--|--|--:|--:|--:|--:|--:|']
    for e in order:
        t=[v for j,v in jobs.items() if j[0]==e]
        lines.append(f'|E{e}|{TASKS[e][0]}|{t.count("done")}|{t.count("running")}|{sum(t.count(k) for k in ("testing","queued","waiting"))}|{t.count("failed")}|{len(t)}|')
    for j,v in jobs.items():
        if v in ('running','failed'):
            e,s,b,tag=j
            p=sorted(LOG.glob(tag+'-*.log'))[-1]
            lines.append(f'\n- {v} [{tag} {b} s{s}](../logs/{p.name})')
    p=ROOT/'reports/PREFIX_STATUS.md'
    p.with_suffix('.tmp').write_text('\n'.join(lines)+'\n')
    p.with_suffix('.tmp').replace(p)
    if all(v=='done' for v in jobs.values()):return True
    if shutil.disk_usage(ROOT).free<8*1024**3:return
    free=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used','--format=csv,noheader,nounits'],text=True)
    todo=[j for j,v in jobs.items() if v=='queued']
    for row in free.splitlines():
        g,name,mem=row.split(', ')
        if not todo:break
        if g not in list('0124567') or 'V100' not in name or int(mem)>=128:continue
        e,s,b,tag=todo.pop(0)
        check(e)
        subprocess.run(['bash',str(P/'commit_launch.sh'),g,tag,'prefix_run.py',str(e),b,'both'],check=True)
        time.sleep(.3)
if __name__=='__main__':
    lock=(LOG/'prefix-queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['JAX_ENABLE_COMPILATION_CACHE']='false'
    while True:
        try:
            if tick():break
        except (SystemExit,subprocess.CalledProcessError) as exc:note('paused',exc)
        time.sleep(20)
