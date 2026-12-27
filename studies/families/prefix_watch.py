"""Finalize datasets separately from network publication and offline diagnostics."""
import os,sys,subprocess,fcntl,time,json
from prefix_spec import *
P=Path(__file__).parent
LOG=ROOT/'logs'
def todo(e,s):
    return [(b+c,modeldir(e,s)/(b+c+'.diag.json')) for b in bases(e)[:5] for c in cases(e)]
def diag_table(e):
    lines=[f'# E{e} · offline history diagnostic','',
        'For each method, queries were made at the episode start points of the same 8 training-distribution histories. Distribution models draw 64 samples from the same history. Discrete tasks use action probabilities and continuous ones use commands. Variance is the sum of coordinate variances.',
        'The KDE multimodal ratio of the first axis does not represent the whole multidimensional distribution. The long-range effect is the squared change of the action vector under the same noise when the latest L are kept and earlier transitions are masked. The policy error is the continuous MSE or the discrete argmax error rate. This diagnostic is separate from the evaluation Return.','',
        '|seed|Method|Episode|Sample MSE|Latent variance|Action variance|Latent multimodal ratio|Action multimodal ratio|Long-range effect|Policy error|','|--|--|--:|--:|--:|--:|--:|--:|--:|--:|']
    count=0
    for s in SEEDS:
        for m,path in todo(e,s):
            if not path.exists():continue
            rows=json.loads(path.read_text())['rows']
            assert len(rows)==TASKS[e][2]
            count+=1
            for r in rows:
                lines.append(f'|{s}|{m}|'+''.join((f'{r[a]:.5g}' if a in r else '—')+'|' for a in
                    ['episode','sample_mse','latent_variance','action_variance','latent_peak_fraction','action_peak_fraction','action_shift','action_error']))
    lines.insert(2,f'{count}/{len(todo(e,42))*3} policies checked.')
    p=out(e)/'diagnostics.md'
    p.with_suffix('.part').write_text('\n'.join(lines)+'\n')
    p.with_suffix('.part').replace(p)
def launch(name,cmd):
    with (LOG/(name+'.log')).open('a') as f:
        return subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
if __name__=='__main__':
    lock=(LOG/'prefix-watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    diag=None
    attempted=set()
    final={}
    counts={}
    while True:
        for e in TASKS:
            n=sum(p.exists() for s in SEEDS for _,p in todo(e,s))
            if n!=counts.get(e):
                diag_table(e)
                counts[e]=n
            if e not in final and not (ROOT/f'reports/E{e}.md').exists() and all(raw(e,s,m,sp).exists() for s in SEEDS for m in methods(e) for sp in SPLITS):
                final[e]=launch(f'prefix-E{e}-finish',['bash',str(P/'prefix_finish.sh'),str(e)])
                note('checking',e)
            if diag and diag.poll() is None:continue
            for s in SEEDS:
                if (e,s) in attempted or all(p.exists() for _,p in todo(e,s)):continue
                if all((modeldir(e,s)/(m+'.json')).exists() for m,_ in todo(e,s)):
                    attempted.add((e,s))
                    diag=launch(f'diag{e}-{s}',['taskset','-c','0-3',sys.executable,'-Bu',str(P/'prefix_diag.py'),str(e),str(s)])
                    note('diagnostic',e,s)
                    break
        if all((ROOT/f'reports/E{e}.md').exists() and counts[e]==len(todo(e,42))*3 for e in TASKS):break
        time.sleep(25)
