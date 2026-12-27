"""Only the remaining approved E20 seeds. One process per unoccupied V100."""
import subprocess as sub, sys, fcntl, time, os, datetime
from config_next import *
from lineage import validate_replay
def idle(blocked):
    txt=sub.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    for row in txt.splitlines():
        g,n,m,u=map(str.strip,row.split(','))
        if g in ('0','1','2','4','5','6','7') and g not in blocked and 'V100' in n and int(m)<128 and int(u)==0:
            yield g

def main():
    active={}
    retry={}
    while True:
        for s,(gpu,proc,path) in list(active.items()):
            code=proc.poll()
            if code is None:continue
            path.with_suffix('.rc').write_text(str(code)+'\n')
            print('finished',s,gpu,code,flush=True)
            if code not in (0,8):
                print('check failed worker',path,flush=True)
                return 1
            if code==8:retry[s]=time.time()+25
            del active[s]
        if (ROOT/'STOP').exists():return 0
        done={s for s in range(43,47) if all(output("E20",s,sp,k).is_file()
                   for sp,streams in STREAM['E20'].items() for k in streams)}
        if len(done)==4 and not active:
            store(ROOT/'status.json',dict(timestamp=datetime.datetime.now().isoformat(),replay_passed=True,
                shards={k:len([p for p in (ROOT/'raw').glob(k+'*.npz') if '.part.' not in p.name]) for k in SEEDS},
                extra_E20={},dispatch='complete'))
            return 0
        checked=(ROOT/'checks/E20-replay.json').exists()
        pending=[s for s in range(43,47) if s not in active and s not in done and retry.get(s,0)<time.time()]
        if checked and pending and not (ROOT/'PAUSE').exists():
            validate_replay()
            for gpu,s in zip(idle({v[0] for v in active.values()}),pending):
                log=ROOT/'logs'/f'E20-{s}-main-{int(time.time())}.log'
                with log.open('x') as f:
                    proc=sub.Popen(['bash',str(HERE/'device.sh'),gpu,'E20',str(s)],stdout=f,stderr=sub.STDOUT)
                print('start',s,gpu,proc.pid,log,flush=True)
                active[s]=(gpu,proc,log)
        store(ROOT/'status.json',dict(timestamp=datetime.datetime.now().isoformat(),replay_passed=checked,
                shards={k:len([p for p in (ROOT/'raw').glob(k+'*.npz') if '.part.' not in p.name]) for k in SEEDS},
                extra_E20={s:g for s,(g,p,f) in active.items()}))
        time.sleep(7)
if __name__=='__main__':
    os.umask(0o077)
    with (ROOT/'controller.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(main())
