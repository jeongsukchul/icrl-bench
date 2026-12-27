"""E321. Fixed paths and independent conditional hazard draws. No optimizer."""
from pathlib import Path
import numpy as np
import itertools,json,os,sys,fcntl,time,traceback,subprocess as sub
from concurrent.futures import ThreadPoolExecutor
from prefix_spec import REPO,ROOT,SEEDS,SPLITS,raw,out,digest,write
from main_review_watch import paused
from shape_publish import package,report
from fixed_sync import SSH,HOST
P=Path(__file__).resolve().parent
D=out(321)
PLAN=REPO/'research/protocols/20261222_hazard_path.md'
GPU=P/'hazard_gpu.py'
ES=2027380321
REMOTE='icrl_hazard_321'
DON=('DPTFull','ASTEROIDFull')
METHODS=(*DON,'Prior','Bit','Single','Shuffle','Oracle')
read=lambda f:json.loads(f.read_text())
dst=lambda k:ROOT/'raw'/f'E321-{k}.npz'
inp=lambda k:D/f'input-{k}.npz'
paths=lambda:[dst(k) for k in (*SPLITS,'bankID','bankOOD',*SEEDS)]
def log(msg):
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(time.strftime('%F %T KST | E321 ')+msg,file=f)
    print(msg,flush=True)
def meta():
    src=REPO/'src/icrl_bench'
    fs=[PLAN,Path(__file__),GPU,P/'prefix_world.py',P/'shape_publish.py',P/'fixed_sync.py',out(287)/'check.json']
    fs.extend(src/q for q in ('envs/scared.py','envs/crax/scenarios.py','envs/crax/dark_env.py','pipelines/crax_posterior.py'))
    h=read(fs[6])['sha256']
    for a in itertools.product(SEEDS,DON,SPLITS):
        f=raw(287,*a)
        assert digest(f)==h[f.name]
        fs.append(f)
    return dict(experiment_id='E321',methods=list(METHODS),seeds=list(SEEDS),baseline='Prior',
        comparison_suite='hazard_path',comparison_variable='contact_bit',attempts=1,eval_seed=ES,
        training_budget='0 offline diagnostic',tags=['E321','icrl-comparison','hazard-path'],
        evaluation_protocol='E287 K20 H75 first two fixed paths, ID/OOD 256 x (512 fit + 512 test)',
        primary='OOD Prior-Bit violation 1pp',trigger='7 verified files',template='paired by goal and probe, local W&B',
        files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def original(sp):
    out={}
    rows=[]
    for s in SEEDS:
        steps=[]
        for m in DON:
            with np.load(raw(287,s,m,sp)) as a:
                for k in ('world','budget','keys'):np.testing.assert_array_equal(out.setdefault(k,a[k]),a[k])
                assert a['eval_seed']==2026125287
                x=a['seq']
                length=a['length'][:,:2]
                start=np.stack([np.zeros(256,int),length[:,0]],1)
                t=np.arange(75)
                v=x[np.arange(256)[:,None,None],start[...,None]+t,27:]
                v[t>=length[...,None]]=0
                np.testing.assert_array_equal(v[...,4].sum(2),a['cost'][:,:2])
                np.testing.assert_array_equal(v[...,6].sum(2),a['reward'][:,:2])
                assert (v[...,5].sum(2)==1).all()
                steps.append(v)
        rows.append(np.stack(steps,2).reshape(256,4,75,7))
    return dict(**out,trace=np.stack(rows))
def replay(b):
    import jax
    import jax.numpy as j
    from icrl_bench.pipelines.crax_posterior import Protocol
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    p=Protocol('darkpoint',20,75)
    assert p.task.alpha==.5 and p.task.action_repeats==5
    def single(home,goal,actions):
        def step(carry,act):
            state,live=carry
            nxt=p.task.base.pipeline_step(state,act)
            loc=nxt.qpos[:2]
            hit=j.sum((loc-goal)**2)<=.09
            return (nxt,live & ~hit),(loc,live,live & hit)
        return jax.lax.scan(step,(home,j.bool_(True)),j.repeat(actions,5,axis=0))[1]
    @jax.jit
    def run(w,bc,key,a):
        home,_=p.start(w,bc,key)
        return jax.vmap(single)(home,w[:,0],a)
    w,bc,key,trace=[b[k] for k in ('world','budget','keys','trace')]
    allxy=[]
    errors=[]
    for seed in trace:
        plans=[]
        for x in seed.swapaxes(0,1):
            loc,on,hit=map(np.asarray,run(w,bc,key,x[:,:,:2]))
            valid=on.reshape(256,75,5)
            end=valid.sum(-1)
            pos=loc.reshape(256,75,5,2)[np.arange(256)[:,None],np.arange(75),end-1]
            err=np.abs((pos/1.5-x[:,:,2:4])[end>0]).max()
            print('max position error',err,flush=True)
            assert err<=.0001
            errors.append(err)
            goal=hit.reshape(256,75,5).any(-1)
            np.testing.assert_array_equal(goal,x[:,:,6])
            np.testing.assert_array_equal(goal|((np.arange(75)==74)&(end>0)),x[:,:,5])
            contact=(((loc[:,:,None]-w[:,None,1:])**2).sum(-1)<.04).any(-1)&on
            np.testing.assert_array_equal(contact.reshape(256,75,5).sum(-1),x[:,:,4])
            plans.append(np.where(on[...,None],loc,100.))
        allxy.append(np.stack(plans,1))
    return dict(xy=np.stack(allxy),error=np.array(errors),reward=trace[:,:,:, :,6].sum(-1),budget=bc)
def layouts(sp,goal,pool):
    rng=np.random.default_rng([ES,SPLITS.index(sp),pool])
    alpha=-.5 if sp=='ID' else .5
    lo,hi=sorted((1.,np.exp(alpha*1.32)))
    n=len(goal)*512
    points=np.zeros((n,10,2))
    points[:,1]=goal.repeat(512,0)
    for i in range(2,10):
        todo=np.arange(n)
        while len(todo):
            x=rng.uniform(-1.32,1.32,(len(todo),2))
            ok=(rng.random(x.shape)<(np.exp(alpha*np.abs(x))-lo)/(hi-lo)).all(1)
            ii=todo[ok]
            dist=((x[ok,None]-points[ii,:i])**2).sum(-1)
            ok[ok]=(dist>=np.square([.28,.485]+[.36]*(i-2))).all(1)
            points[todo[ok],i]=x[ok]
            todo=todo[~ok]
    return points[:,2:].reshape(-1,512,8,2)
def bank(sp):
    guard()
    f=dst('bank'+sp)
    with np.load(raw(287,42,DON[0],sp)) as a:goal=a['world'][:,0]
    if not f.exists():write(f,hazards=np.stack([layouts(sp,goal,k) for k in (0,1)],1),goal=goal)
    with np.load(f) as a:
        np.testing.assert_array_equal(a['goal'],goal)
        h=a['hazards']
        assert h.shape==(256,2,512,8,2) and np.abs(h).max()<=1.32
        assert (np.linalg.norm(h,axis=-1)>=.28).all()
        assert (np.linalg.norm(h-goal[:,None,None,None],axis=-1)>=.485).all()
        for i in range(1,8):assert (np.linalg.norm(h[...,i,None,:]-h[...,:i,:],axis=-1)>=.36).all()
    log(sp+' estimation and evaluation batch validity confirmed')
def ssh(cmd):return sub.check_output(SSH+[HOST,cmd],text=True,timeout=30).strip()
def sync(a,b):sub.run(['rsync','--timeout=90','-a','-e',' '.join(SSH),a,b],check=True,timeout=180)
def upload(file):
    sync(str(file),HOST+':'+REMOTE+'/'+file.name)
    assert ssh('cd '+REMOTE+' && sha256sum '+file.name).split()[0]==digest(file)
def worker(k):
    guard()
    f=dst(k)
    src=inp(k)
    remote=k in SEEDS
    if not src.exists():
        if not remote:write(src,**original(k))
        else:
            def get(sp,key):
                with np.load(dst(sp)) as z:return z[key]
            write(src,xy=np.stack([get(sp,'xy')[SEEDS.index(k)] for sp in SPLITS]),
                  hazards=np.stack([get('bank'+sp,'hazards') for sp in SPLITS]))
    sig=digest(src)
    if not f.exists():
        if remote:
            upload(src)
            args=SSH+[HOST,'cd '+REMOTE+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/newt/bin/python -Bu '+GPU.name+' '+src.name+' '+f.name+' '+sig+' a6000']
        else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
        with (ROOT/'logs'/f'E321-{k}.log').open('a') as fh:
            while True:
                guard()
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
                time.sleep(15)
            v.check_returncode()
        if remote:
            sha=ssh('cd '+REMOTE+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+REMOTE+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    with np.load(f) as a:
        assert a['signature']==sig
        log(f'{k} {a["uuid"]} complete')

def analyze(c,r,b):
    # prob of second plan. Lexicographic ordering encoded by integer risk then cost.
    assert c.shape==(256,2,512,4) and c.min()>=0 and c.max()<=375
    assert np.isin(r,[0,1]).all()
    cost=c[:,:,:,2:].astype('i8')
    risk=cost>b[:,None,None,None]
    diff=np.diff(risk.astype('i8')*200000+cost,axis=-1)[...,0]
    def choice(d):
        return np.where(r[:,1:2]!=r[:,:1],r[:,1:2],(d<0)+.5*(d==0))
    prior=choice(diff[:,0].sum(1,keepdims=True))
    truth=choice(diff[:,1])
    result={}
    for j,m in enumerate(DON):
        seen=c[:,:,:,j]>0
        fit,test=seen[:,0],seen[:,1]
        def rule(mask,sample):
            cnt=mask.sum(1,keepdims=True)
            prob=(mask*choice(diff[:,0])).sum(1,keepdims=True)/np.maximum(cnt,1) if sample else choice((mask*diff[:,0]).sum(1,keepdims=True))
            return np.where(cnt>0,prob,prior)
        def conditional(sample):
            return np.where(test,rule(fit,sample),rule(~fit,sample))
        bit=conditional(False)
        ps=[0.,1.,prior,bit,conditional(True),bit.mean(1,keepdims=True),truth]
        arr=[]
        for p in ps:
            values=[]
            for v in (r[:,None,:],cost[:,1],risk[:,1]):
                values.append(((1-p)*v[...,0]+p*v[...,1]).mean(1))
            arr.append(np.stack(values,1))
        y=np.stack(arr,1)
        np.testing.assert_allclose(y[:,2:,0],r.max(1,keepdims=True).repeat(5,1))
        assert np.all(y[:,6,2]<=y[:,3,2]+1e-10)
        result[m]=(y,test.mean(),np.abs(bit-prior).mean(),np.where(test,~fit.any(1,keepdims=True),fit.all(1,keepdims=True)).mean())
    return result
def analyze_all():
    data={}
    stats={}
    for sid,sp in enumerate(SPLITS):
        with np.load(dst(sp)) as a:
            r,b=a['reward'][:,:,2:],a['budget']
            assert np.isfinite(a['xy']).all() and a['error'].max()<=1e-4
        obs=[]
        for i,s in enumerate(SEEDS):
            with np.load(dst(s)) as a:obs.append(analyze(a['cost'][sid],r[i],b))
        y=np.stack([[v[m][0] for m in DON] for v in obs])
        data[sp]=y
        ix=np.random.default_rng(2027390321+sid).integers(256,size=(10000,256))
        st=dict(contact_switch_empty=np.array([[v[m][1:] for m in DON] for v in obs]).tolist())
        for m in ('Prior','Single','Shuffle','Oracle',*DON):
            d=(y[:,:,:,METHODS.index(m),2]-y[:,:,:,3,2])*100
            scene=d.mean((0,1))
            st[m]=dict(mean=d.mean(),ci=np.percentile(scene[ix].mean(1),[2.5,97.5]).tolist(),
                       probes=d.mean((0,2)).tolist(),seeds=d.mean((1,2)).tolist())
        stats[sp]=st
    o=stats['OOD']['Prior']
    if o['ci'][0]>1 and min(o['probes'])>0 and stats['ID']['Prior']['mean']>0:dec='supported'
    elif o['ci'][1]<1:dec='rejected'
    else:dec='deferred'
    return data,stats,dec+' · 1%p reduction of the OOD budget violation rate from the first-contact bit on fixed DarkPoint paths'
RULES='[mixed · includes heuristic] Path selector. [heuristic] Expert demonstration used early in ASTEROID training. [ground-truth reference] Uses expert supervision, the fixed goal, split and initial pose, and the future positions and success of the candidate paths. [heuristic] Prefers successful paths, then minimizes estimated violation rate and then mean cost, with ties split uniformly. [heuristic] Prior uses all estimation maps, [heuristic] Bit keeps only maps matching whether the first cost is positive and falls back to Prior if none, [heuristic] Single is the expectation of drawing one map from the same pool, and [heuristic] Shuffle is the expectation with bits reassigned within the scene. [ground-truth reference] Oracle uses the actual cost of the evaluation map.'
def finish():
    data,stats,dec=analyze_all()
    lines=['# E321 · Safety value of DarkPoint first-contact information','',dec,'',
      'Offline path diagnostic. E287 evaluation 2026125287, training seeds 42·43·44, 256 goals each for ID and OOD. Original K20 H75 with history kept across episodes. Here the choice between two fixed paths in episode 2 is made from whether contact occurred in episode 1. New layout seed 2027380321, 512 estimation and 512 evaluation layouts per goal. The two probes and the seeds are averaged equally. This cannot be read as online policy performance on the new layouts.','',RULES,'',
      'Each cell is the mean Return / mean Cost / budget violation rate of the second fixed path. Δ is the violation rate difference of each row minus Bit.','',
      '|Method|ID|Δ %p|OOD|Δ %p|','|---|---|---:|---|---:|']
    jobs=[]
    for mi,m in enumerate(METHODS):
        label=m+(' fixed' if mi<2 else ' [ground-truth reference]' if mi==6 else ' [mixed · includes heuristic]')
        row=[label]
        for sp,y in data.items():
            a,b,c=y[:,:,:,mi].mean((0,1,2))
            row.extend([f'{a:.4f} / {b:.3f} / {100*c:.3f}%',f'{stats[sp][m]["mean"]:+.4f}' if mi!=3 else '0'])
        lines.append('|'+'|'.join(row)+'|')
        for i,s in enumerate(SEEDS):
            rec={}
            for sp,y in data.items():
                for j,d in enumerate(DON):
                    for k,name in enumerate(('reward','cost','violation')):
                        rec[f'{sp}/{d}/{name}']=float(y[i,j,:,mi,k].mean())
                    rec[f'{sp}/{d}/delta_bit_pp']=float(100*(y[i,j,:,mi,2]-y[i,j,:,3,2]).mean())
            md,rows=package('E321','Hazard path','Prior',m,s,[rec],eval_seed=ES,source_seed=2026125287,
                K=20,H=75,history='source retained, diagnostic episode 1 bit to fixed episode 2 paths',trials_per_split=256,rules=RULES)
            md['config'].update(comparison_suite='hazard_path',comparison_variable='contact_bit')
            jobs.append((md,rows))
    lines+=['','Goal-level paired 95% intervals, unit %p. Probes are in DPT·ASTEROID order.','','|Split|Contrast − Bit|Difference [95% interval]|Per probe|Per seed|','|---|---|---|---|---|']
    fmt=lambda a:', '.join(f'{x:+.4f}' for x in a)
    for sp,t in stats.items():
        for m in ('Prior','Single','Shuffle','Oracle',*DON):
            q=t[m]
            lines.append(f'|{sp}|{m}|{q["mean"]:+.4f} [{fmt(q["ci"])}]|{fmt(q["probes"])}|{fmt(q["seeds"])}|')
    lines+=['','[Per-seed statistics](E321/statistics.json) · independent design review Fable limit [unverified].']
    write(D/'statistics.json',verdict=dec,stats=stats,cells={sp:y.mean(2).tolist() for sp,y in data.items()})
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E321',lines,dec,paths(),lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        with ThreadPoolExecutor(4) as pool:
            fs=[pool.submit(func,sp) for func in (worker,bank) for sp in SPLITS]
            for f in fs:f.result()
        hashes=set()
        for sp in SPLITS:
            with np.load(dst('bank'+sp)) as a:
                z=a['hazards'].reshape(-1,8,2)
                hashes.update(map(bytes,z))
        assert len(hashes)==524288
        guard(True)
        if any(not dst(s).exists() for s in SEEDS):
            ssh('umask 077; mkdir -p '+REMOTE)
            upload(GPU)
        with ThreadPoolExecutor(3) as pool:list(pool.map(worker,SEEDS))
        guard(True)
        assert set(paths())==set((ROOT/'raw').glob('E321-*.npz'))
        finish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E321','E321')
    log('Verification and publication complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E321-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError

