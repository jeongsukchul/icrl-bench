"""E333. Separate direct and latent first-reward responses on E332 pairs."""
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
import json
import room_twins as old

E='E333'
D=out(333)
PLAN=REPO/'research/protocols/20261222_room_paths.md'
RULES=PLAN.read_text().split('## Inputs and design')[1].split('## Pre-registered verdict')[0].strip()
GPU=P/'paths_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_333'
TASK=old.TASK
keys=old.keys
import hashlib
ES=2026125332
DONORS=('DPT','ASTEROID')
BASE=old.ARMS[:2]
eq=np.testing.assert_array_equal
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dst(d,s):return ROOT/'raw'/f'E333-{d}-{s}.npz'
def paths():return [dst(d,s) for d,s in keys]
KINDS=old.ARMS[2:]
MODES=['P00','P11','P01','P10','Center','Fixed']
ARMS=BASE+[k+m for k in KINDS for m in MODES]
def inputs(d,s):
    old.checked(d,s)
    with np.load(old.inp(d,s)) as b,np.load(old.dst(d,s)) as a:
        h=10*d
        idx=a['index'];lengths=a['lengths'];u=a['actions'];starts=a['starts']
        nr=len(a['pairs'])
        x=np.zeros((len(idx),2,40*h,13),'f')
        for donor in range(2):
            y=starts.reshape(-1,40,2).copy()
            pre=np.empty((2*nr,40,h,2),int)
            post=np.empty_like(pre)
            for t in range(h):
                pre[:,:,t]=y
                y=(y+MOVES[u[donor,:,t::h]]).clip(0,d-1)
                post[:,:,t]=y
            for i in np.flatnonzero(idx[:,0]==donor):
                _,sid,g,w=idx[i];j=sid*nr+g;L=lengths[i];t=np.arange(L)
                x[i,:,:L,:12]=np.column_stack((pre[j].reshape(-1,2)[:L]*2/(d-1)-1,t//h/40,t%h/h,
                    np.eye(5)[u[donor,j,:L]],post[j].reshape(-1,2)[:L]*2/(d-1)-1,t%h==h-1))
                x[i,1,L-1,12]=1
        assert hashlib.sha256(x.tobytes()).hexdigest()==a['tokens']
        return dict(dim=d,seed=s,eval_seed=ES,history=x,query=a['query'],index=idx,lengths=lengths,
            tokens=a['tokens'],modelcode=digest(CODE),protocol=digest(PLAN),source=digest(old.dst(d,s)),
            **{k:b[k] for k in old.old.FILES})
def meta():
    old.guard(True)
    hashes=read(old.D/'check.json')['sha256']
    fs=[PLAN,Path(__file__),CODE,GPU,Path(old.__file__),old.D/'manifest.json',old.D/'check.json',
        P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        prev=old.dst(d,s)
        assert hashes[prev.name]==digest(prev)
        fs.extend([prev,inp(d,s)])
    return dict(experiment_id=E,baseline=['DPT','ASTEROID','P11'],comparison_suite='room_paths',
        comparison_variable='feedback_path',methods=ARMS,seeds=list(SEEDS),eval_seed=ES,noise_seed=2027400332,
        attempts=1,tags=[E,'icrl-comparison','darkroom-paths'],training_budget='0 frozen E83 E84',
        evaluation_protocol='offline E332 matched first-reward inputs ID/OOD K40 H100/200 retained',
        primary='Hard OOD DPT donor Gaussian8 Center-P11 stay pp',
        trigger='6 verified files',template='paired effects, support, controls, W&B',
        files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(key):
    guard()
    d,s=key
    f=dst(d,s)
    if f.exists():return
    src=inp(d,s)
    sig=digest(src)
    if d==20:
        upload(src)
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu paths_gpu.py '+src.name+' '+f.name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
    with (ROOT/'logs'/f'E333-{d}-{s}.log').open('a') as fh:
        while True:
            guard()
            v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
            if v.returncode!=75:break
            time.sleep(15)
        v.check_returncode()
    if d==20:
        sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
        tmp=f.with_suffix('.incoming')
        sync(HOST+':'+R+'/'+f.name,str(tmp))
        assert digest(tmp)==sha and not f.exists()
        tmp.replace(f)
    log(f'E333 {TASK[d]} s{s} first reward queries complete')

def checked(d,s):
    with np.load(dst(d,s)) as raw,np.load(old.dst(d,s)) as source:
        assert raw['signature']==digest(inp(d,s)) and raw['dim']==d and raw['seed']==s
        assert raw['device'] in ((1,2,3) if d==20 else (0,2,4,7,1,5,6))
        idx=raw['index'];eq(idx,source['index'])
        pos=source['pos'];target=source['query'][:,:2]
        eq(target,np.float32(pos*2/(d-1)-1))
        keep=((pos[:,None]+MOVES).clip(0,d-1)==pos[:,None]).all(-1)
        ref=(source['prob'].astype(float).mean(3)*keep[:,None,None]).sum(-1)
        data={'stay':[ref[:,1,:2]]}
        empty=np.zeros((len(idx),2))
        for k in ('outside_radius','outside_box','distance','within','radius'):data[k]=[empty]
        diffs=[]
        for j,m in enumerate(KINDS):
            p=raw['p'+m].astype(float);z=raw['z'+m]
            assert p.shape==(len(idx),6,32,5) and z.shape==(len(idx),2,32,1 if j==0 else 8,2)
            assert np.isfinite(z).all() and np.isfinite(p).all() and p.min()>=0
            np.testing.assert_allclose(p.sum(3),1,rtol=0,atol=1e-6)
            if not j:eq(p[:,4],p[:,5])
            stay=(p.mean(2)*keep[:,None]).sum(2)
            diffs.append(stay[:,:2]-ref[:,:,2+j])
            data['stay'].append(stay)
            orig=z[:,[0,1,0,1,1,1]].astype(float)
            mu=orig.mean((2,3),keepdims=True)
            radius=np.percentile(np.linalg.norm(orig-mu,axis=-1),95,axis=(2,3))
            actual=z[:,[0,1,1,0,1,1]].copy()
            actual[:,4]=target[:,None,None,:]+(z[:,1]-z[:,1].mean(2,keepdims=True))
            actual[:,5]=target[:,None,None,:]
            lengths=np.linalg.norm(actual-mu,axis=-1)
            data['outside_radius'].append((lengths>radius[:,:,None,None]+1e-7).mean((2,3)))
            data['outside_box'].append((np.abs(actual)>1).any(-1).mean((2,3)))
            shift=np.linalg.norm(z[:,1].astype(float).mean(2)-target[:,None],axis=-1).mean(1)
            data['within'].append(shift[:,None]<=radius+1e-7)
            data['radius'].append(radius*(d-1)/2)
            data['distance'].append(np.linalg.norm(actual.astype(float).mean(3)-target[:,None,None],axis=-1).mean(2)*(d-1)/2)
        data={k:np.concatenate(v,1) for k,v in data.items()}
        return idx,data,np.stack(diffs,2)

def verdict(q,err):
    dec='on hold'
    if q['pairs']>=20 and None not in q['seeds'] and err<=0.5:
        if q['mean']>=18 and q['ci'][0]>0 and min(q['seeds'])>0:dec='supported'
        elif q['ci'][1]<18:dec='rejected'
    return dec+' · hypothesis that on Hard OOD DPT collection, moving the Gaussian8 center to the first reward location increases the stay probability by at least 18%p'

def finish():
    stats={};jobs=[];maxerr=0.;support=[]
    table=['|Difficulty|Split|Collection|Method|Stay %|Versus DPT %p|Versus ASTEROID %p|Mean distance in cells|Outside radius %|Out of range %|','|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    effects=['|Difficulty|Split|Collection|Estimator|Contrast|Probability difference %p [95%]|Seeds 42·43·44|Pairs|Rows|','|---|---|---|---|---|---|---|---:|---:|']
    for d,case in TASK.items():
        n=d*d//10
        boot=np.random.default_rng(2027390333+d).integers(n,size=(10000,n))
        stats[case]={}
        data=[checked(d,s) for s in SEEDS]
        for s,(ix,values,diffs) in zip(SEEDS,data):
            rows=[{'query':1} for m in ARMS]
            for h,donor in enumerate(DONORS):
                for sid,sp in enumerate(SPLITS):
                    use=(ix[:,0]==h)&(ix[:,1]==sid)
                    assert use.any()
                    maxerr=max(maxerr,float(np.abs(diffs[use].mean(0)).max()*100))
                    val={k:v[use].mean(0) for k,v in values.items()}
                    for j,row in enumerate(rows):
                        z={k:float(v[j]) for k,v in val.items() if k=='stay' or j>=2}
                        z.update(n=int(use.sum()),vs_dpt=z['stay']-val['stay'][0],vs_asteroid=z['stay']-val['stay'][1])
                        row.update({f'{sp}/{donor}/{k}':v for k,v in z.items()})
            for j,m in enumerate(ARMS):
                base='ASTEROID' if j==0 else 'DPT' if j==1 or m.endswith('P11') else KINDS[(j-2)//6]+'P11'
                md,rr=package(E,'DarkRoom Paths',case+'-'+base,case+'-'+m,s,[rows[j]],eval_seed=ES,K=40,H=10*d,
                    history='retained',pairs_per_split=n,noise_seed=2027400332,rules=RULES)
                md['config'].update(comparison_suite='room_paths',comparison_variable='feedback_path',
                                    training_budget='0 frozen E83 E84')
                jobs.append((md,rr))
        ids=np.concatenate([np.column_stack((v[0],np.full(len(v[0]),s))) for s,v in zip(SEEDS,data)])
        data={k:np.concatenate([v[1][k] for v in data]) for k in data[0][1]}
        for sid,sp in enumerate(SPLITS):
            stats[case][sp]={}
            for h,donor in enumerate(DONORS):
                use=(ids[:,0]==h)&(ids[:,1]==sid)
                v={k:a[use].mean(0) for k,a in data.items()}
                scores=data['stay'][use]*100
                avg=scores.mean(0)
                label=f'|{case}|{sp}|{donor}|'
                for j,m in enumerate(ARMS):
                    extra='—|—|—' if j<2 else f"{v['distance'][j]:.4f}|{100*v['outside_radius'][j]:.4f}|{100*v['outside_box'][j]:.4f}"
                    mark='†' if j>=2 and (j-2)%6>=2 else ''
                    table.append(label+f'{m}{mark}|{avg[j]:.4f}|{avg[j]-avg[0]:+.4f}|{avg[j]-avg[1]:+.4f}|'+extra+'|')
                result=stats[case][sp][donor]={}
                for j,m in enumerate(KINDS):
                    ix=2+6*j
                    a,b,c,e,f,g=scores[:,ix:ix+6].T
                    subrows=result[m]={}
                    for key,diff in [('Center-P11',f-b),('Fixed-P11',g-b),('P10-P00',e-a),('P01-P00',c-a),
                                     ('interaction',b-c-e+a),('P11-P01',b-c),('P11-P10',b-e),('P11-P00',b-a)]:
                        rec=subrows[key]=old.effect(diff,ids[use],boot)
                        l,r=rec['ci']
                        means=', '.join(f'{z:+.3f}' if z is not None else 'missing' for z in rec['seeds'])
                        effects.append(label+f"{m}|{key}|{rec['mean']:+.4f} [{l:+.4f}, {r:+.4f}]|{means}|{rec['pairs']}|{rec['rows']}|")
                    inside=data['within'][use,ix+4].astype(bool)
                    support.append([case,sp,donor,m,int(inside.sum()),len(inside),float((f-b)[inside].mean()) if inside.any() else None])
    dec=verdict(stats['Hard']['OOD']['DPT']['Gaussian8']['Center-P11'],maxerr)
    lines=['# E333 · DarkRoom first-reward transmission path','',dec,'',RULES,'',
        '† [mixed · includes heuristic]. DPT and ASTEROID are the original outputs on the reward history. An offline diagnostic; rollout performance was not measured.',
        f'Maximum mean difference from the E332 original {maxerr:.6f}%p. 95% intervals from resampling goal pairs. Distance is from the sample mean to the current location. Radius and range are for diagnosis.',
        '',*effects,'',*table,'','|Difficulty|Split|Collection|Estimator|Mean center shift within the original radius|All|Center−P11 %p on those rows|','|---|---|---|---|---:|---:|---:|']
    for case,sp,donor,m,n,total,v in support:
        val='not applicable' if v is None else f'{v:+.4f}'
        lines.append(f'|{case}|{sp}|{donor}|{m}|{n}|{total}|{val}|')
    lines+=['','[Statistics](E333/statistics.json) · [existing paired history](E332.md) · Fable limit [unverified]']
    assert len(jobs)==120
    write(D/'statistics.json',verdict=dec,stats=stats,maxerr=maxerr,support=support)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report(E,lines,dec,paths(),lambda:jobs)
    log(E+' '+dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(20,s).exists() for s in SEEDS):
            ssh('umask 077; mkdir -p '+R)
            upload(GPU)
            upload(CODE)
        with ThreadPoolExecutor(6) as pool:list(pool.map(worker,keys))
        guard(True)
        finish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],check=True,timeout=360)
    except sub.SubprocessError as err:log(str(err))
    guard(True)
    from finalize import finalize
    finalize(E,E)
    log(E+' verification and publishing complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        old.guard(True)
        assert not any(f.exists() for f in paths())
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        for k in keys:
            bank=inputs(*k)
            print(k,len(bank['index']))
            write(inp(*k),**bank)
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
