"""E310 older versus recent goal information under a shared unknown support."""
from pathlib import Path
import os,sys,itertools,json,time,ctypes as ct,fcntl,subprocess as sub,traceback
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import numpy as np
from scipy.spatial.distance import cdist
from fixed_trial import REPO,ROOT,P,out,raw,read,digest,write,paused
from shape_publish import report,package
import reach_geometry as geo
from reach_memory_gpu import clouds
from fixed_sync import SSH,HOST
D=out(310)
PLAN=REPO/'research/protocols/20261222_reach_memory.md'
SS=(64,65,66)
SP=('ID','OOD','Mix')
ARMS=('Both','Recent','Fixed','First','ExactPair','Known')
GPU=P/'reach_memory_gpu.py'
REMOTE='icrl_reach_310'
def bank(s):return raw(310,s,'Memory','bank')
def dst(s):return raw(310,s,'Memory','integral')
def meta():
    files=[Path(__file__),PLAN,GPU,P/'fixed_sync.py',P/'reach_geometry.py',*geo.FILES[3:]]
    return dict(experiment_id='E310',comparison_suite='reach_memory',comparison_variable='retained_hits',
        methods=['Memory'],references=list(ARMS),seeds=list(SS),attempt=1,baseline='Recent',training_budget='0 updates, FP64 geometry',
        eval_seed=[2027140310+1000*s for s in SS],bootstrap_seed=2027150310,K=3,H=300,retained_history=True,
        trials_per_split=288,particles=65536,expected=6,primary='Mix Both minus Recent pp',threshold='Both minus Fixed >=1 pp, Both minus Recent lower bound >0, see protocol',
        evaluation_protocol='offline joint event second hit <=250, third within 50 steps, uniform split weights',
        tags=['E310','icrl-comparison','diagnostic'],trigger='six archives, replays, GPU and CPU crosschecks',
        template='ID OOD balanced, by seed',protocol=digest(PLAN),
        files={str(f.relative_to(REPO)):digest(f) for f in files})
def guard():
    if paused(310):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and digest(D/'registered.md')==digest(PLAN)
    assert read(D/'manifest.json')==meta()
@geo.lru_cache(None)
def arm():
    from screen_world import World
    return World(74,'ID')
def trace(start,cmd,goals):
    w=arm()
    t=np.empty((300,5))
    arr=[np.ascontiguousarray(goals),start,np.ascontiguousarray(cmd/.195),np.zeros(8),t]
    assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in arr)
    w.run(ct.c_void_p(w.env.physics.model.ptr._address),1,3,*[ct.c_void_p(a.ctypes.data) for a in arr])
    assert np.isfinite(t).all()
    return t
def hits(x):
    return np.flatnonzero(x[:,4]+.01*(x[:,:2]**2).sum(1)>1e-10)+1
def generate(seed):
    if paused(310):raise SystemExit(8)
    r=np.random.default_rng(seed)
    start=r.uniform(-1,1,2)*[np.pi,np.deg2rad(160)]
    commands=geo.points(r,18)
    angles,u=r.uniform(-np.pi,np.pi,2),r.random(2)
    lo=np.array([[0.],[.15]])
    goals=np.sqrt(lo**2+u*(.195**2-lo**2))[:,:,None]*np.stack((np.cos(angles),np.sin(angles)),1)
    prefix=np.zeros((2,300,2))
    paths=np.zeros((2,16,50,2))
    when=np.full((2,2),301,dtype=int)
    for j,g in enumerate(goals):
        dummy=np.vstack([g,[2.,2.]])
        x=trace(start,commands[:3],dummy)
        prefix[j]=x[:,2:4]
        h=hits(x)
        assert len(h)<=2
        when[j,:len(h)]=h
        a,t=when[j]
        for k,(left,end) in enumerate(((0,a),(a,t))):
            if left>300:break
            d=np.linalg.norm(prefix[j,left:]-g[k],axis=1)
            assert left+1+next(iter(np.flatnonzero(d<.05)),len(d))==end
        if t>250:continue
        for i in range(16):
            cmd=commands[[0,1,i+2]]
            q=x if not i else trace(start,cmd,dummy)
            np.testing.assert_allclose(x[:t],q[:t],atol=1e-12,rtol=0)
            paths[j,i]=q[t:t+50,2:4]
            if i==0:
                target=geo.points(r,1,lo[j,0])[0]
                y=trace(start,cmd,np.vstack([g,target]))
                z=next(iter(np.flatnonzero(np.linalg.norm(paths[j,i]-target,axis=1)<.05)),50)
                np.testing.assert_allclose(y[:t+min(z+1,50),:4],q[:t+min(z+1,50),:4],atol=1e-12)
                assert next(iter(hits(y[t:t+50])),51)==z+1
    return dict(start=start,seed=seed,cmd=commands,goals=goals,when=when,prefix=prefix,paths=paths)
def assemble(s,pool):
    if bank(s).exists():return
    rows=list(pool.map(generate,[2027140310+1000*s+i for i in range(96)]))
    guard()
    write(bank(s),**{k:np.stack([v[k] for v in rows]) for k in rows[0]})
    print(time.strftime('%T'),s,'physical traces checked',flush=True)
def remote(src,output):
    guard()
    def ssh(command):
        return sub.check_output(SSH+[HOST,command],text=True,timeout=30).strip()
    def sync(a,b):
        sub.run(['rsync','--timeout=60','-a','-e',' '.join(SSH),a,b],check=True,timeout=120)
    ssh('umask 077; mkdir -p '+REMOTE)
    for f in [GPU,src]:
        sync(str(f),HOST+':'+REMOTE+'/'+f.name)
        assert ssh('cd '+REMOTE+' && sha256sum '+f.name).split()[0]==digest(f)
    guard()
    command=('cd '+REMOTE+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" '
        '~/miniconda3/envs/newt/bin/python -Bu '+GPU.name+' '+src.name+' '+output.name+' '+digest(src)+' a6000')
    sub.run(SSH+[HOST,command],check=True,timeout=900)
    h=ssh('cd '+REMOTE+' && sha256sum '+output.name).split()[0]
    tmp=output.with_suffix('.incoming')
    sync(HOST+':'+REMOTE+'/'+output.name,str(tmp))
    assert digest(tmp)==h and not output.exists()
    tmp.replace(output)
def device(s):
    guard()
    if dst(s).exists():return
    if s==65:return remote(bank(s),dst(s))
    exe=Path.home()/'miniconda3/envs/fasttd3/bin/python'
    sub.run([str(exe),'-Bu',str(GPU),str(bank(s)),str(dst(s)),digest(bank(s)),'v100'],check=True,timeout=900)
def cross():
    # One common batch checked on both device types. No repeated evaluation.
    file=D/'paired_bank.npz'
    output=D/'paired_out.npz'
    with np.load(bank(64)) as z:
        i=np.flatnonzero((z['when'][:,:,1]<=250).all(1))[:2]
        assert len(i)==2
        if not file.exists():write(file,**{k:z[k][i] for k in ['prefix','paths','when','seed']})
        with np.load(file) as f:
            for k in f.files:np.testing.assert_array_equal(f[k],z[k][i])
    if not output.exists():remote(file,output)
    with np.load(dst(64)) as a,np.load(output) as b:
        assert b['signature'].item()==digest(file) and 'A6000' in str(b['name'])
        for k in ('counts','dens'):np.testing.assert_array_equal(a[k][i],b[k])
    print('V100 A6000 sentinel counts identical',flush=True)
def cpucheck(z,j,n,d):
    for k,pts in enumerate(clouds(z['seed'][j])):
        ring=np.linalg.norm(pts,axis=1)>=.15
        assert ring.sum()==d[k]
        for side,(a,b) in enumerate(z['when'][j]):
            if b>250:continue
            if k<2:
                path=z['prefix'][j,side,:a] if k==0 else z['prefix'][j,side,a:b]
                dist=cdist(pts,path,'sqeuclidean')<.0025
                good=(dist[:,-1]&~dist[:,:-1].any(1))[:,None]
                ix=slice(k,k+1)
            else:
                good=np.stack([geo.contact(p,pts) for p in z['paths'][j,side]],1)
                ix=slice(2,18) if k==2 else slice(18,34)
            np.testing.assert_array_equal(n[side,:,ix],np.stack([good.sum(0),good[ring].sum(0)]))
def results(s):
    with np.load(bank(s)) as f:z=dict(f)
    with np.load(dst(s)) as f:
        assert f['signature'].item()==digest(bank(s))
        assert ('A6000' if s==65 else 'V100') in str(f['name'])
        n=f['counts'];d=f['dens']
        print(s,f['name'],f['idx'],f['version'],flush=True)
    assert n.shape==(96,2,2,34) and d.shape==(96,4)
    np.testing.assert_array_equal(z['seed'],2027140310+s*1000+np.arange(96))
    assert np.all(n[:,:,1]<=n[:,:,0]) and np.all(n>=0) and np.all(d>0)
    for i in np.flatnonzero((z['when'][:,:,1]<=250).any(1))[[0,-1]]:cpucheck(z,i,n[i],d[i])
    y=np.zeros((96,2,6)); w=np.zeros((96,2,2))
    valid=z['when'][:,:,1]<=250
    fallback=switched=0
    for i,j in np.argwhere(valid):
        a=n[i,j]
        den=np.array([[65536]*4,d[i]])
        like=a[:,:2]/den[:,:2]
        both,second,first=like.prod(1),like[:,1],like[:,0]
        weights=[]
        for probs in (both,second,np.ones(2),first):
            fallback+=int(not probs.sum())
            weights.append(probs[1]/probs.sum() if probs.sum() else .5)
        exact=float((np.linalg.norm(z['goals'][i,j],axis=1)>=.15).all())/(1+(1-(.15/.195)**2)**2)
        w[i,j]=weights[:2]
        weights=np.array([*weights,exact,j])
        prob=a[:,2:18]/den[:,2,None]
        choice=((1-weights[:,None])*prob[0]+weights[:,None]*prob[1]).argmax(1)
        y[i,j]=100*a[j,18+choice]/den[j,3]
        switched+=int(choice[0]!=choice[1])
    assert (y>=0).all() and (y<=100).all()
    return y,w,valid,fallback,switched
def calc():
    stats={};metrics={s:{} for s in SS}
    cells=['|Split|Seed|'+ '|'.join(ARMS)+'|Both−Recent %p|','|---'*9+'|']
    rows=[results(s) for s in SS]
    y,w,v,fb,sw=map(np.stack,zip(*rows))
    ix=np.random.default_rng(2027150310).integers(0,96,(10000,3,96))
    for ixsp,sp in enumerate(SP):
        a=y[:,:,ixsp] if ixsp<2 else y.mean(2)
        delta=a[:,:,:1]-a[:,:,1:]
        boots=delta[np.arange(3)[None,:,None],ix].mean((1,2))
        ci=np.percentile(boots,[2.5,97.5],axis=0)
        stats[sp]=dict(rate=a.mean((0,1)).tolist(),diff=delta.mean((0,1)).tolist(),ci=ci.tolist(),by=delta.mean(1).tolist())
        for i,s in enumerate(SS):
            vals=a[i].mean(0)
            gap=delta[i,:,0].mean()
            cells.append(f'|{sp}|{s}|'+''.join(f'{x:.4f}|' for x in [*vals,gap]))
            metrics[s][sp+'/both_minus_recent_pp']=float(gap)
            for label,x in zip(ARMS,vals):metrics[s][sp+'/'+label+'_pct']=float(x)
            if ixsp<2:
                metrics[s][sp+'/brier']=float(((w[i,:,ixsp,0][v[i,:,ixsp]]-ixsp)**2).mean())
    stats['diagnostic']=dict(eligible=v.sum((0,1)).tolist(),fallback=int(fb.sum()),
        switches=int(sw.sum()),brier=np.mean(((w-np.arange(2)[None,None,:,None])[v])**2,axis=0).tolist())
    mix=stats['Mix']
    ok=(mix['diff'][1]>=1 and min(mix['ci'][0][:2])>0 and min(x[0] for x in mix['by'])>0
        and min(stats[t]['diff'][0] for t in SP[:2])>=0)
    fail=mix['ci'][1][1]<1 or mix['ci'][1][0]<=0
    verdict='decision-value candidate for previous-goal memory' if ok else 'below threshold · additional decision value of the two observations below the criterion' if fail else 'on hold · additional value of previous-goal memory uncertain'
    return stats,metrics,cells,verdict
def run():
    guard()
    with ProcessPoolExecutor(6) as pool:
        for s in SS:assemble(s,pool)
    with ThreadPoolExecutor(3) as pool:list(pool.map(device,SS))
    guard()
    cross()
    stats,metrics,cells,verdict=calc()
    rules=PLAN.read_text().split('## Method')[1].split('## Verdict')[0].strip()
    diag=stats['diagnostic']
    lines=['# E310 · Reacher3 additional value of first-goal memory','',verdict,'',rules,'',
           '10,000 paired resamples of start-point pairs within seed. [Per-seed diagnostic](E310/cells.md).',
           f"Second reach within 250: {diag['eligible']} out of 288 each for ID·OOD. Likelihood-sum-0 fallback in {diag['fallback']} cases. Both·Recent Brier {diag['brier']}, Fixed 0.25. Path changed in {diag['switches']} cases.",
           '|Split|'+ '|'.join(ARMS)+'|','|---'*7+'|']
    for sp in SP:lines.append('|'+sp+'|'+''.join(f'{x:.3f}%|' for x in stats[sp]['rate']))
    lines+=['','|Split|Contrast|Difference %p|95% interval|64 / 65 / 66|','|---'*5+'|']
    for sp in SP:
        d=stats[sp]
        for name,a,b,c,v in zip(ARMS[1:],d['diff'],*d['ci'],np.array(d['by']).T):
            lines.append(f'|{sp}|Both−{name}|{a:+.3f}|[{b:+.3f}, {c:+.3f}]|'+' / '.join(f'{x:+.3f}' for x in v)+'|')
    jobs=[]
    for s,row in metrics.items():
        md,rec=package('E310','Reacher3 memory','Recent','Memory',s,[row],K=3,H=300,history='two hit times within episode one',rules=rules)
        md['config'].update(comparison_suite='reach_memory',comparison_variable='retained_hits',eval_seed=2027140310+1000*s)
        jobs.append((md,rec))
    files=[f(s) for s in SS for f in [bank,dst]]
    guard()
    if not (D/'check.json').exists():
        (D/'cells.md').write_text('\n'.join(['# E310 · third-goal reach area (%)',rules,*cells])+'\n')
        write(D/'statistics.json',**stats)
        (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
        report('E310',lines,verdict,files,lambda:jobs)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in files}
    assert read(D/'statistics.json')==stats and read(D/'check.json')['verdict']==verdict
    try:
        from length_finish import publish,pending
        publish([j for j in jobs if pending(j)])
    except Exception:traceback.print_exc()
    from finalize import finalize
    guard()
    finalize('E310','E310')
if __name__=='__main__':
    if sys.argv[1]=='register':
        D.mkdir(exist_ok=True)
        assert not paused(310) and not any(D.iterdir()) and not any(f(s).exists() for s in SS for f in [bank,dst])
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
        guard()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
