from control_checks import *
import fcntl,subprocess,shutil
L=ROOT/'logs'
P=Path(__file__).parent
def tick(e):
    validate(e)
    tasks=(['TrainTruth','TrainCurrent','Expert','FM','Gaussian','Point'] if e==114 else
           ['ExpertApproach','ExpertPush','ExpertLower','Replay','Relative','Balanced','Hierarchy'])
    pending=[]
    for b in tasks:
        for seed in (SEEDS[:1] if b=='Expert' else SEEDS):
            tag=f'E{e}-{(tasks.index(b)+1)*100+seed}'
            names=['Truth'+b,'Shuffle'+b] if b in ('FM','Gaussian','Point') else [b]
            if all(raw(e,seed,m,sp).exists() for m in names for sp in SPLITS):continue
            logs=sorted(L.glob(tag+'-*.pid'))
            if logs:
                p=logs[-1]
                rc=p.with_suffix('.rc')
                if not rc.exists() and (Path('/proc',p.read_text().strip()).exists() or time.time()-p.stat().st_mtime<30):continue
                if not rc.exists() or rc.read_text().strip()!='8':raise RuntimeError('check '+str(p))
            pending.append((tag,b))
    n=len(list((ROOT/'raw').glob(f'E{e}-*.npz')))
    if n==(len(REACH) if e==114 else len(PUSH))*6:return True
    if not pending or shutil.disk_usage(ROOT).free<8*1024**3:return
    for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used','--format=csv,noheader,nounits'],text=True).splitlines():
        gpu,device,mem=line.split(', ')
        if not pending:break
        if gpu not in '0124567' or 'V100' not in device or int(mem)>127:continue
        tag,b=pending.pop(0)
        subprocess.run(['bash',str(P/'commit_launch.sh'),gpu,tag,'control_checks.py',b],check=True)
        time.sleep(.4)
if __name__=='__main__':
    e=int(sys.argv[1])
    lock=(L/f'E{e}-queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not tick(e):time.sleep(7)
    note('finished',e)
