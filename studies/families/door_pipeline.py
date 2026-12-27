"""Resume with the same seeds. Never rerun a failed worker within this process."""
from pathlib import Path
import fcntl,time,os,sys,subprocess as sp,concurrent.futures as cf,traceback
P=Path(__file__).resolve().parent
ROOT=P.parents[1]/'runs/track_a_1215/families_1218'
LOG=ROOT/'logs'
D=ROOT/'reports/E235'
def log(msg):
    line=time.strftime('%Y-%m-%d %H:%M:%S KST')+' | E235 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def task(script,*args):
    label='-'.join(map(str,(script,*args)))
    with (LOG/f'E235-{label}.log').open('a') as file:
        log('start '+label)
        code=sp.call([sys.executable,'-Bu',str(P/(script+'.py')),*map(str,args)],stdout=file,stderr=sp.STDOUT)
        log(f'exit {code} '+label)
        if code:raise RuntimeError(label)
def main():
    from door235 import METHODS,SEEDS,M,RAW,CASES,REFS,guard
    from door_data import dataset
    with cf.ThreadPoolExecutor(3) as pool, cf.ThreadPoolExecutor(12) as eval_pool:
        train={pool.submit(task,'door_student',s):s for s in SEEDS if not (M/f's{s}-FM.pt').exists()}
        waiting=set(SEEDS)
        results=[]
        while waiting:
            guard()
            for future,s in train.items():
                if future.done():future.result()
            for s in sorted(waiting):
                if (M/f's{s}-FM.pt').exists():
                    waiting.remove(s)
                    for name in ('FM','FMVerify','ASTEROID','DPT','Point','Gaussian','GMM4','DPTReplay'):
                        results.append(eval_pool.submit(task,'door_student',s,name))
            if waiting:time.sleep(10)
        for r in cf.as_completed(results):r.result()
    while len(list(RAW.glob('SCOUT*.json')))<len(CASES)*len(REFS):
        guard();time.sleep(30)
    task('door_finish')
if __name__=='__main__':
    with (LOG/'E235-pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except BaseException:
            log('incomplete. See E235-pipeline.log, preserve failed attempts.');raise
