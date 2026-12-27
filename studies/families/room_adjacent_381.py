"""E381. Local direction permutations on fixed E380 trajectories."""
import fcntl,itertools,json,os,sys,subprocess,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from math import comb
import numpy as np
from fixed_trial import REPO,ROOT,P,read,digest,write,out,paused,SPLITS
from shape_publish import report,package
from main_review_watch import log as note

D=out(381)
PLAN=REPO/'research/protocols/20261223_room_adjacent.md'
SEEDS=(42,43,44)
METH=('DPT','ASTEROID','Point','Gaussian8','FM8','Uniform')
JOBS=list(itertools.product((20,10),SEEDS,METH))
COLS='exposed nonempty included A R P B Q gap order identity availability count miss_far miss_absent miss_present'.split()
def log(msg):note('E381 '+msg)
def dst(d,s,m):return ROOT/'raw'/f'E381-{d}-{s}-{m}.npz'
def src(d,s,m):return ROOT/'raw'/f'E380-{d}-{s}-{m}Escape.npz'
def meta():
    files=[PLAN,Path(__file__),P/'shape_publish.py',P/'fixed_trial.py',out(380)/'check.json',out(380)/'manifest.json']
    return dict(experiment_id='E381',comparison_suite='room_adjacent',comparison_variable='proposal',
        baseline='Uniform',methods=METH,seeds=SEEDS,eval_seed='E380: 2041600380+100*d+s, second +10000',
        K=1,H=[100,200],groups=[20,80],trials_per_goal=32,retained_history=True,attempt=1,
        protocol=digest(PLAN),training_budget='CPU diagnostic 0 updates',tags=['E381','room-adjacent','icrl-comparison'],
        primary='Hard OOD FM8 P-A',threshold=2,expected=len(JOBS),trigger='36 checked arrays',
        evaluation_protocol='first nonreturn adjacent opportunity, all paths',template=COLS,
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(381):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)

# Given U eligible names and L distinct commands, a uniform relabelling
# misses every eligible name with probability C(5-U,L)/C(5,L).
BVAL=np.array([[0 if not u else (1-comb(5-u,l)/comb(5,l))/u for l in range(6)] for u in range(5)])
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
def measure(d,starts,world,actions,reward,candidates):
    goal=np.broadcast_to(world[None,:,None,:],starts.shape).reshape(-1,2)
    pos=starts.reshape(-1,2).copy()
    n=len(pos);h=actions.shape[-1]
    a=actions.reshape(n,h);r=reward.reshape(n,h);c=candidates.reshape(n,h,8)
    seen=np.zeros((n,d*d),bool);prev=pos.copy()
    score=np.zeros((n,len(COLS)));hit=np.zeros(n,bool);rows=np.arange(n)
    failed=~r.any(1)
    for t in range(h):
        mask=(~hit)&(score[:,0]==0)&(abs(pos-goal).sum(1)==1)&(goal!=prev).any(1)
        w=rows[mask]
        xy=(pos[w,None,:]+MOVES[:4]).clip(0,d-1)
        valid=(xy!=pos[w,None]).any(2)&(xy!=prev[w,None]).any(2)&~seen[w[:,None],xy[:,:,0]*d+xy[:,:,1]]
        desired=(xy==goal[w,None]).all(2)
        assert (valid&desired).sum()==len(w)
        present=(c[w,t,:,None]==np.arange(5)).any(1)
        offered=present[:,:4]&valid
        u=valid.sum(1);k=offered.sum(1)
        ok=(desired&offered).any(1);A=r[w,t]
        assert not np.any(A&~ok)
        R=ok/np.maximum(k,1)
        P0=(k>0)/u
        B=BVAL[u,present.sum(1)]
        Q=(1-(1-u/5)**8)/u
        score[w]=np.stack([np.ones(len(w)),k>0,ok,A,R,P0,B,Q,P0-A,A-R,R-P0,P0-B,B-Q,
                           np.zeros(len(w)),~ok&failed[w],ok&failed[w]],1)
        prev,pos=pos,(pos+MOVES[a[:,t]]).clip(0,d-1)
        seen[rows,pos[:,0]*d+pos[:,1]]=True
        assert np.array_equal((pos==goal).all(1),r[:,t])
        hit|=r[:,t]
    score[:,-3]=failed&(score[:,0]==0)
    np.testing.assert_array_equal(score[:,-3:].sum(1),failed)
    np.testing.assert_allclose(score[:,9:13].sum(1),score[:,3]-score[:,7],atol=1e-14)
    return score.reshape(*starts.shape[:-1],len(COLS))

def batch(d,s,m):
    guard()
    path=dst(d,s,m);f=src(d,s,m)
    assert digest(f)==read(out(380)/'check.json')['sha256'][f.name]
    with np.load(f) as b:
        assert b['method']==m+'Escape' and b['seed']==s and b['dim']==d
        starts=b['starts'];world=b['world']
        assert starts.shape==(2,d*d//5,32,2) and b['reward'].shape==starts.shape[:-1]+(10*d,)
        x=measure(d,starts,world,b['actions'],b['reward'],b['candidates'])
    sig=digest(D/'manifest.json')
    if not path.exists():write(path,x=x,cols=COLS,manifest=sig,source=digest(f))
    with np.load(path) as v:
        assert v['manifest']==sig and v['source']==digest(f)
        np.testing.assert_array_equal(v['cols'],COLS)
        np.testing.assert_array_equal(v['x'],x)
    return (d,s,m),(x.mean(2)*100,world,starts)

def verdict(fm,uniform,ident):
    mean,lo,hi,*seeds=fm
    if not uniform[1]<=0<=uniform[2]:return 'on hold · 0 not contained in the uniform-control interval'
    if mean>=2 and min(lo,*seeds)>0 and ident[0]>=0:return 'supported · FM8 direction·order loss when adjacent to the first goal'
    if hi<2:return 'below practical size · FM8 direction·order loss when adjacent to the first goal'
    return 'on hold · FM8 direction·order loss when adjacent to the first goal'

def label(m):return ('[heuristic] ' if m=='Uniform' else '[mixed · includes heuristic] ')+m
def publish(rows):
    jobs=[];stats={};seedvals=[]
    for d,title in [(20,'Hard'),(10,'Easy')]:
        g=d*d//5
        indices=np.random.default_rng(381+d).integers(g,size=(10000,g))
        for s,m in itertools.product(SEEDS,METH):
            arr,world,starts=rows[d,s,m]
            np.testing.assert_array_equal(world,rows[d,42,'Uniform'][1])
            np.testing.assert_array_equal(starts,rows[d,s,'Uniform'][2])
            vals={sp+'/'+k:float(v) for sp,x in zip(SPLITS,arr) for k,v in zip(COLS,x.mean(0))}
            md,series=package('E381','Room adjacent','Uniform',title+m,s,[vals],eval_seed=2041600380+100*d+s,K=1,H=d*10,
                history='full within episode',trials_per_split=g*32,source='E380 '+label(m)+'Escape',attempts=1)
            md['config'].update(comparison_suite='room_adjacent',comparison_variable='proposal')
            jobs.append((md,series))
        for j,sp in enumerate(SPLITS):
            data={m:np.stack([rows[d,s,m][0][j] for s in SEEDS]) for m in METH}
            for m in METH:
                for tag,x in [(label(m),data[m])]+([] if m=='FM8' else [(label('FM8')+' − '+label(m),data['FM8']-data[m])]):
                    v=x.mean(0)
                    ci=np.percentile(v[indices].mean(1),[2.5,97.5],axis=0)
                    stats[title,sp,tag]=np.column_stack([v.mean(0),ci.T,x.mean(1).T])
    dec=verdict(*(stats['Hard',sp,label(m)][8] for sp,m in [('OOD','FM8'),('OOD','Uniform'),('ID','FM8')]))
    rules=PLAN.read_text().split('## Scope and handling\n')[1].split('## Verdict and publishing')[0].strip()
    lines=['# E381 · DarkRoom direction and order when adjacent to the first goal','',dec,'',rules,'',
           '[Seeds and paired differences, per-goal resampling intervals](E381/contrasts.md). % relative to all paths, differences in %p. gap=P−A, order=A−R, identity=R−P, availability=P−B, count=B−Q. miss_far is a failure without an eligible opportunity. Fable limit [unverified].','',
           '|Environment|Split|Method|'+'|'.join(COLS)+'|','|---|---|---|'+'---|'*len(COLS)]
    cells=['# E381 · all seeds and paired diagnostics (% or %p)',rules,'','|Environment|Split|Method|Item|Mean|Lower|Upper|42|43|44|','|---|---|---|---|---|---|---|---|---|---|']
    for (task,sp,m),v in stats.items():
        prefix=f'|{task}|{sp}|{m}|'
        if ' − ' not in m:lines.append(prefix+'|'.join(f'{z:.4f}' for z in v[:,0])+'|')
        for k,row in zip(COLS,v):cells.append(prefix+k+'|'+'|'.join(f'{z:.6f}' for z in row)+'|')
    (D/'contrasts.md').write_text('\n'.join(cells)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E381',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)

def pipeline():
    guard(True)
    rows={}
    with ProcessPoolExecutor(6) as pool:
        pending=[pool.submit(batch,*j) for j in JOBS]
        for job in as_completed(pending):
            cell,val=job.result()
            rows[cell]=val
            if len(rows)%4==0:log(f'{len(rows)}/{len(JOBS)} checked')
    assert set(rows)==set(JOBS)
    guard(True)
    assert set((ROOT/'raw').glob('E381-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:
        traceback.print_exc()
        log('W&B sync error. The verified report is published and only the missing records are recovered.')
    guard(True)
    from finalize import finalize
    finalize('E381','E381')
    log('publishing complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E381-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        guard(True)
        assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
