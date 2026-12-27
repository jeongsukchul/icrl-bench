"""Publish validated method pairs as ready and finalize once per registered hypothesis."""
import fcntl,sys,time,subprocess,concurrent.futures,traceback,os
from length_report import *
def publish(batch):
    if not batch:return
    from e40_stream import main
    chunk=lambda jobs:main(lambda:jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(chunk,[batch[n::3] for n in range(min(len(batch),3))]))
def pending(entry):
    p=ROOT/'reports/wandb'/(entry[0]['id']+'.json')
    return not p.exists()
def review(i):
    d=out(i)
    code=REPO/'studies/families'
    audit={173:'route',174:'risk',175:'match',176:'match'}[i]
    text='Review only. Do not run commands. Review the pre-registered verdict and limitations against the design, the actual numbers and the code. English, at most 200 words.\n'
    for f in [PLAN,d/'draft.md',d/'training.md',code/f'length_{audit}.py',code/'length_report.py']:
        text+=f.read_text().split('[Local W&B]')[0][:14000]+'\n'
    if i==174:text+=(d/'frontier.md').read_text()[:1500]
    result=ROOT/f'checks/E{i}-review.md'
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=text,
                         capture_output=True,text=True,timeout=125)
        (ROOT/f'checks/E{i}-review.err').write_text(r.stderr)
        if r.returncode==0:result.write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as e:note('review unavailable',e)
def run(i):
    check(i)
    if (ROOT/f'reports/E{i}.md').is_file():return
    seen=set(); refs={}
    while True:
        check(i)
        batch=[]
        for s in SEEDS:
            for kind,m in ([('train',m) for m in fits(i)]+[('eval',m) for m in methods(i)]):
                if (s,m,kind) in seen:continue
                if kind=='train':
                    entry=training(i,m,s)
                    if entry is None:continue
                else:
                    if not all(raw(i,s,m,sp).exists() for sp in SPLITS):continue
                    entry=validate(i,m,s,refs)[0]
                if pending(entry):batch.append(entry)
                seen.add((s,m,kind))
        if len(seen)==len(SEEDS)*(len(fits(i))+len(methods(i))):break
        try:publish(batch)
        except Exception:traceback.print_exc()
        time.sleep(18)
    build(i)
    entries=json.loads((out(i)/'entries.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        review_result=pool.submit(review,i)
        for _ in range(2):
            try:publish([x for x in entries if pending(x)])
            except Exception:traceback.print_exc()
        review_result.result()
    from finalize import finalize
    finalize(f'E{i}',f'E{i}')
if __name__=='__main__':
    i=int(sys.argv[1])
    with (ROOT/f'logs/E{i}-length.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(i)
