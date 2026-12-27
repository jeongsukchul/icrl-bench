"""Live, read-only reconciliation of dispatch, recovery, reports and paired arrays."""
from fixed_trial import *
from main_dispatch import L,D,J,key
from main_review_watch import log
import fcntl
from pathlib import Path
def put(p,txt):
    tmp=p.with_suffix('.pending')
    tmp.write_text(txt+'\n');tmp.replace(p)
def audit(i,c):
    d=out(i)
    check=read(d/'check.json')
    report=d.with_suffix('.md').read_text()
    assert check['verdict'] in report and len(check['sha256'])==54
    stats=read(d/'stats.json')
    assert stats['verdict']==check['verdict']
    for m in ARMS:
        for sp in SPLITS:
            vals=[]
            for s in c['seeds']:
                for t in c['seeds']:
                    f=path(i,m,s,t,sp)
                    assert digest(f)==check['sha256'][f.name]
                    with np.load(f) as z:
                        assert z['protocol']==c['protocol'] and z['eval_seed']==c['eval_seed']
                        vals.append(z['success'][:,1].astype(float))
            x=np.array(vals).reshape(3,3,-1)
            estimate=(3*x.trace(axis1=0,axis2=1)-x.sum((0,1))).mean()*100/6
            np.testing.assert_allclose(estimate,stats['stats'][m][sp]['delta'],rtol=0,atol=1e-9)
    return stats
def overview(cfg,cache,started):
    state=read(J)
    rows=['# Main study status','',time.strftime('%F %T KST')+' · [Registered conditions](../E242/registered.md) · [Run log](../../../RESEARCH.log) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
          'CPU · [E241 Door verifier transfer](../E241.md) Verification complete. [mixed · includes heuristic] [heuristic] One of 4 was selected by the difference between the actual displacement in the contact record and the prediction of each candidate. [ground-truth reference] Displacement based on the target link and joint.','',
          'GPU · [mixed · includes heuristic] [heuristic] After the first episode, swap once to another seed of the same method. All tasks are compared regardless of episode-1 success. One method has 18 raw data files, and one experiment 54. Each completion is shown after the raw data hashes and recomputation of all contrasts of the second episode.','',
          '|Experiment|Task|ASTEROID|DPT|FM|Status|','|---|---|---|---|---|---|']
    current=[];done=0;events=0;flag=[];summary=[]
    ledger=read(ROOT/'chat/delivery.json')['events']
    for i,c in cfg.items():
        d=out(i);title=c['comparison_suite'].split()[0];fin=d.with_suffix('.md').exists()
        if fin and i not in cache:
            cache[i]=audit(i,guard(i))
            log(f'E{i} 54 hashes and the independent formula for the 3×3 contrasts match · '+cache[i]['verdict'])
        if fin:
            delivered=ledger.get(f'E{i}',{}).get('state') in ('queued','queued_with_warning')
            events+=int(delivered)
            st=f'[Verification complete](../E{i}.md)'+(' · notice received' if delivered else ' · checking notice')
            if i==244:st+=' · [Recovery record](../E244/technical.md)'
            stats=cache[i]['stats']
            summary.append('|'+title+'|'+'|'.join('%+.2f'%stats[m]['OOD']['delta'] for m in ARMS)+'|'+cache[i]['verdict']+'|')
        else:st='stop marker' if paused(i) else 'in progress or waiting'
        cells=[]
        for m in ARMS:
            item=state.get(key(i,m),{})
            files=[path(i,m,*a) for a in pairs(c) if path(i,m,*a).exists()]
            cnt=len(files);done+=cnt
            if fin or cnt==18:cells.append('18/18');continue
            stage=item.get('state','waiting')
            if stage in ('running','quarantined'):
                if stage=='quarantined' or not Path('/proc/'+str(item.get('pid',-1))).exists():
                    stage='needs checking';flag.append(key(i,m))
                elif files and time.time()-max(f.stat().st_mtime for f in files)>1800:
                    stage='no file for 30 minutes';flag.append(key(i,m))
                else:current.append(m+' '+item['device'])
            cells.append(f"{stage} {item.get('device','')} {cnt}/18")
        if not fin and state.get(key(i,'report'),{}).get('state')=='quarantined':flag.append(key(i,'report'))
        rows.append('|'+ '|'.join([f'[E{i}](../E{i}/manifest.json)',title,*cells,st])+'|')
    rows+=['',f'Verified {len(cache)}/8 · notices received {events}/8 · saved {done}/432 · needs checking {flag or "none"}','',
           '## OOD episode-2 success rate difference (%p, keep−swap)','',
           '|Task|ASTEROID|DPT|FM|Registered primary verdict|','|---|---|---|---|---|',*summary,'',
           'Existing tasks and training seeds reused. Per-task cumulative Return, mean Cost and episode violation rate, whether they are defined, and the all-episode tables are in each report. The verdict is not used as automatic approval of the next study.']
    put(D/'overview.md','\n'.join(rows))
    if time.time()-started>300:log(f'Main {done}/432 saved · {len(cache)}/8 verified · {events}/8 notices received · running {current} · needs checking {flag}');started=time.time()
    return started,events
if __name__=='__main__':
    with (D/'overview.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cache={};started=0;cfg={i:read(out(i)/'manifest.json') for i in BASE}
        while not (REPO/'research/PAUSE_AUTONOMY').exists():
            started,n=overview(cfg,cache,started)
            if n==len(cfg) or sys.argv[1:]!=['watch']:break
            if not Path('/proc/'+(L/'main-dispatch.pid').read_text().strip()).exists() and time.time()-J.stat().st_mtime>300:
                log('Dispatcher finished; undelivered or incomplete items need checking in the progress table');break
            time.sleep(30)
