"""Schedule one method per idle V100. The launcher checks all ownership locks again."""
from parity_spec import *
from intervention_queue import BASE,work
from pathlib import Path
import time,subprocess,fcntl,os,traceback
P=Path(__file__).parent
logs=ROOT/'logs'
def busy(tag,pids):
    pid=pids.get(tag)
    if not pid:return 'pending'
    rc=pid.with_suffix('.rc')
    if rc.exists():
        if rc.read_text().strip()=='8':return 'pending'
        allow=logs/(tag+'.retry')
        if allow.exists() and allow.stat().st_mtime>rc.stat().st_mtime:return 'pending'
        return 'failed'
    try:
        cmd=Path('/proc',pid.read_text().strip(),'cmdline').read_bytes()
        if tag.encode() in cmd:return 'running'
    except (FileNotFoundError,ProcessLookupError):pass
    return 'missing'
def sweep():
    pids={}
    for path in sorted(logs.glob('E???-*-*.pid')):
        pids[path.stem.rsplit('-',1)[0]]=path
    todo=[];lines=['# Matched label runs','',time.strftime('%F %T %Z'),'','|Task|Done|Active|Failed / missing|Ready to schedule|','|---|---|---|---|---|']
    for i in sorted(TASK,key=lambda e:(e!=195,e)):
        if i in REACH and REACH[i] not in (2,3):continue
        if i==210:continue  # lake_dispatch uses one collector per seed
        check(i)
        ok=(out(i)/'tested').exists()
        done=0; active=[]; failed=[]
        for s in SEEDS:
            for j,m in enumerate(methods(i),1):
                tag=f'E{i}-{100*j+s}'
                if all(raw(i,s,m,sp).exists() for sp in splits(i)):
                    done+=1;continue
                state=busy(tag,pids)
                label=f'{m}-{s}'
                if state=='running':active.append(label)
                elif state!='pending':failed.append(label)
                elif ok and (m!='FMReplay' or (modeldir(i,s)/'ASTEROID.json').exists()):todo.append((tag,str(i),m))
        lines.append(f'|E{i} {TASK[i][0]}|{done}/{3*len(methods(i))}|{", ".join(active)}|{", ".join(failed)}|{ok}|')
    new=work(lines,pids,busy)
    # Keep old runs live. Prioritize the two common reference suites.
    prior=[x for x in todo if x[1] in ('178','189')]
    rest=[x for x in todo if x not in prior]
    # Reserve progress for earlier work. Rotate ready studies by number of active workers.
    from collections import Counter
    running=Counter()
    for row in lines:
        if not row.startswith('|E'):continue
        key=row.split('|')[1].split()[0][1:]
        running[key]=len([z for z in row.split('|')[3].split(', ') if z])
    shared=prior+rest
    # Break ties by least recent dispatch, including across polling cycles.
    # Otherwise a just-finished study can reclaim the same slot indefinitely.
    last={str(i):max((p.stat().st_mtime for tag,p in pids.items()
                      if tag.startswith(f'E{i}-') and
                      not (p.with_suffix('.rc').exists() and p.with_suffix('.rc').read_text().strip()=='8')),
                     default=0) for i in BASE}
    todo=[]
    while new or shared:
        baseline=sum(v for k,v in running.items() if int(k) not in BASE)
        if shared and (not new or not baseline):
            item=shared.pop(0)
        else:
            idx=min(range(len(new)),key=lambda t:(running[new[t][1]],last[new[t][1]]))
            item=new.pop(idx)
            last[item[1]]=time.time()
        running[item[1]]+=1
        todo.append(item)
    (ROOT/'reports/PARITY_STATUS.md').write_text('\n'.join(lines)+'\n')
    if not todo:return
    for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,name','--format=csv,noheader,nounits'],text=True).splitlines():
        gpu,used,name=map(str.strip,line.split(','))
        if gpu not in set('0124567') or 'V100' not in name or int(used)>=128:continue
        tag,i,m=todo.pop(0)
        subprocess.run(['bash',str(P/'commit_launch.sh'),gpu,tag,'intervention_run.py' if int(i) in BASE else 'parity_run.py',i,m],check=True)
        if not todo:break
if __name__=='__main__':
    lock=open(logs/'parityqueue.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not all((ROOT/f'reports/E{i}.md').exists() for i in (*TASK,*BASE)):
        try:sweep()
        except Exception:traceback.print_exc()
        time.sleep(15)
