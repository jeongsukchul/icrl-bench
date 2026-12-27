"""Registered paired DarkRoom history intervention, no training."""
import json
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
D=out(340)
PLAN=REPO/'research/protocols/20261222_room_transfer.md'
GPU=P/'transfer_room_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_340'
ES=(2038500000,2038510000)
TASK=('HardA','HardB')
KINDS=('DPT','ASTEROID')
ARMS=['DPTFromFull','ASTEROIDFromFull','DPTFromRestore','ASTEROIDFromRestore']
keys=list(itertools.product((1,0),SEEDS))
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E340-{d}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in ARMS]
def model(s,m):return modeldir(83,s)/(m+'Full.msgpack')
import room_restore as old
def donors(d):
    return [old.dst(d,s,'ASTEROID'+a) for a in ('Full','Restore') for s in SEEDS]
def bank(d,s):
    base=old.bank(d,s)
    cuts=[];pre=[]
    for f in donors(d):
        with np.load(f) as a:
            eq(a['world'],base['world'])
            eq(a['starts'],base['starts'])
            hit=a['reward']>0
            k=np.where(hit.any(-1),hit.argmax(-1)+1,40)
            cuts.append(k)
            pre.append(np.where(np.arange(40)[None,None,:,None]<k[...,None,None],a['actions'],0))
    cut=np.stack(cuts[:3])
    eq(cut,np.stack(cuts[3:]))
    new=np.zeros_like(base['starts'])
    new[1]=np.random.default_rng([ES[d],20]).integers(20,size=new[1].shape)
    starts=np.where(np.arange(40)[None,None,None,:,None]<cut[...,None,None],base['starts'][None],new[None])
    base.update(starts=starts,prefix=np.stack(pre).reshape(2,3,2,80,40,200),cut=cut,protocol=digest(PLAN),eval_seed=ES[d])
    return base
def meta():
    fs=[Path(__file__),PLAN,SPEC,GPU,CODE,P/'prefix_world.py',P/'shape_publish.py',P/'public_options.py',ROOT/'raw/E56-42-DPT-ID.npz']
    old.guard(True)
    fs.extend([Path(old.__file__),old.D/'check.json',old.D/'manifest.json'])
    for d in range(2):
        for f in donors(d):
            assert digest(f)==read(old.D/'check.json')['sha256'][f.name]
            fs.append(f)
    for d,s in keys:
        fs.append(inp(d,s))
        with np.load(inp(d,s)) as a:
            for k,v in bank(d,s).items():np.testing.assert_array_equal(a[k],v)
        for m in KINDS:
            f=model(s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(SPEC)
            fs.extend((f,f.with_suffix('.json')))
    return dict(experiment_id='E340',baseline=ARMS[:2],comparison_suite='room_transfer',comparison_variable='donor_discovery_history',
        methods=ARMS,seeds=list(SEEDS),eval_seed=list(ES),attempts=1,tags=['E340','icrl-comparison','darkroom-restore'],
        training_budget='0 frozen E83',evaluation_protocol='ID/OOD K40 H200 Hard retained, 80 goals x 2 eval seeds',
        primary='Hard OOD ASTEROID cross-seed transfer of post-reset gain vs half same-seed',template='curves, paired CIs and runs',trigger='24 verified raw files',
        files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(k):
    d,s=k
    guard()
    if all(dst(d,s,m).exists() for m in ARMS):return
    src=inp(d,s)
    sig=digest(src)
    uploaded=False
    with (ROOT/'logs'/f'E340-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu transfer_room_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
                else:args=[sys.executable,'-Bu',str(GPU),str(src),str(dest(d,s)),sig,'v100']
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
            if v.returncode!=75:break
            time.sleep(8)
        v.check_returncode()
    if rem:
        for m in ARMS:
            f=dst(d,s,m)
            if f.exists():continue
            sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+R+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    log(f'E340 {TASK[d]} s{s} 4 arms complete')
RULES=PLAN.read_text().split('## Conditions')[1].split('## Pre-registered criteria')[0].strip()
eq=np.testing.assert_array_equal
def checked(d,s,m,data):
    with np.load(dst(d,s,m)) as a:
        assert a['signature']==digest(inp(d,s)) and a['seed']==s and a['dim']==20 and a['method']==m
        assert a['eval_seed']==ES[d] and a['device'] in ((3,1,2) if a['target']=='a6000' else (0,1,2,4,5,6,7))
        assert a['target'] in (('a6000',) if d else ('a6000','v100'))
        eq(a["cut"],data["cut"])
        for k in ('world','starts'):eq(a[k],data[k])
        x=a['actions']
        assert x.shape==(3,2,80,40,200) and x.max()<5 and x.min()>=0
        p=a['starts'].copy()
        hits=[]
        for u in np.moveaxis(x,-1,0):
            p=(p+np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[u]).clip(0,19)
            hits.append((p==data['world'][None,None,:,None]).all(-1))
        t=np.stack(hits,-1)
        r=t.sum(-1)
        eq(r,a['reward'])
        copied=np.arange(40)<data['cut'][...,None]
        eq(a['copied'],np.broadcast_to(copied[...,None],x.shape))
        eq(a['right'],np.broadcast_to(np.arange(8000).reshape(40,200),x.shape))
        eq(np.where(copied[...,None],x,0),data['prefix'][int(m.endswith('Restore'))])
        return r,x

def estimate(y,ix):
    assert y.shape==(80,)
    return dict(mean=float(y.mean()),ci=np.percentile(y[ix].mean(1),[2.5,97.5]).tolist())
def analyze(delta,ix):
    assert delta.shape==(2,3,3,80)
    matched=np.eye(3,dtype=bool)
    same=delta[:,matched].mean((0,1))
    cross=delta[:,~matched].mean((0,1))
    return dict(S=estimate(same,ix),X=estimate(cross,ix),M=estimate(cross-.5*same,ix),
        matrix=delta.mean((0,3)).tolist(),receivers=[float(delta[:,i,~matched[i]].mean()) for i in range(3)])
def judge(q):
    ok=q['S']['ci'][0]>0
    yes=ok and q['X']['ci'][0]>0 and q['M']['ci'][0]>=0 and min(q['receivers'])>0
    no=ok and (q['X']['ci'][1]<=0 or q['M']['ci'][1]<0)
    return ('supported' if yes else 'rejected' if no else 'on hold')+' · on Hard OOD, at least half of the post-discovery gain of ASTEROID transfers to other seeds'
def label(m):
    return m+(' [mixed · includes heuristic]' if m.endswith('Restore') else '')
def fmt(q):
    return f"{q['mean']:+.3f} [{q['ci'][0]:+.3f}, {q['ci'][1]:+.3f}]"
def finish():
    jobs=[];stats={};audits={};totals={}
    pre=[RULES,'','Combined includes the replay, and follow-up is the contribution from the episode after discovery. Each episode was averaged over all goals and collectors.','']
    curves=['# E340 · Hard history transfer',*pre,'|Evaluation seed|Receiving seed|Split|Method|Contrast|Episode|Return|Cumulative Return|Follow-up Return|Follow-up cumulative Return|Mean Cost|Cumulative Cost|Episode violation rate|Cumulative episode violation rate|','|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|']
    table=['|Split|Method|Combined cumulative Return|Follow-up cumulative Return|Follow-up versus DPTFromFull|Follow-up versus ASTEROIDFromFull|Mean Cost|Episode violation rate|','|---|---|---:|---:|---:|---:|---|---|']
    paired=['|Split|Follow-up ΔReturn versus FromFull|Same S [95%]|Crossed X [95%]|X−S/2 [95%]|Receiving 42·43·44 crossed|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|']
    reward=np.zeros((4,2,3,3,2,80,40),dtype=int)
    suffix=np.zeros_like(reward)
    for d,s in keys:
        i=SEEDS.index(s)
        data=bank(d,s)
        identical=(data['prefix'][0]==data['prefix'][1]).all((-1,-2))
        actions=[]
        for j,m in enumerate(ARMS):
            r,x=checked(d,s,m,data)
            reward[j,d,i]=r
            z=suffix[j,d,i]=np.where(np.arange(40)>=data['cut'][...,None],r,0)
            if j>=2:
                eq(x[identical],actions[j-2][identical])
                audits[f'{ES[d]}-{s}-{m}']=int(identical.sum())
            actions.append(x)
            rows=[dict(episode=t+1) for t in range(40)]
            for h,sp in enumerate(SPLITS):
                for ref in (None,0,1):
                    def series(arr):
                        v=arr[j,d,i,:,h]
                        if ref is not None:v=v-arr[ref,d,i,:,h]
                        return v.mean((0,1))
                    v,w=series(reward),series(suffix)
                    for t,(a,c,b,u) in enumerate(zip(v,v.cumsum(),w,w.cumsum())):
                        baseline='raw value' if ref is None else ARMS[ref]+' as baseline'
                        curves.append(f'|{ES[d]}|{s}|{sp}|{label(m)}|{baseline}|{t+1}|{a:.5f}|{c:.5f}|{b:.5f}|{u:.5f}|not applicable|not applicable|not applicable|not applicable|')
                        if ref is None:
                            rows[t].update({sp+'/reward':float(a),sp+'/cumulative_return':float(c),sp+'/suffix_reward':float(b),sp+'/suffix_cumulative_return':float(u)})
                        else:rows[t][sp+'/suffix_delta_vs_'+ARMS[ref]]=float(u)
            base=ARMS[j-2] if j>=2 else ARMS[1-j]
            md,row=package('E340','DarkRoom Transfer',TASK[d]+'-'+base,TASK[d]+'-'+m,s,rows,eval_seed=ES[d],
                K=40,H=200,history='retained',trials_per_split=240,rules=RULES)
            md['job_type']='eval'
            md['config'].update(comparison_suite='room_transfer',comparison_variable='donor_discovery_history',training_budget='0 frozen E83',donor_seeds=list(SEEDS),distinct_goals=80)
            jobs.append((md,row))
    ix=np.random.default_rng(2038520000).integers(80,size=(10000,80))
    for h,sp in enumerate(SPLITS):
        st=stats[sp]={};totals[sp]={}
        v=suffix[:,:,:,:,h].sum(-1)
        for j,m in enumerate(ARMS):
            full=float(reward[j,:,:,:,h].sum(-1).mean())
            totals[sp][m]=dict(combined=full,suffix=float(v[j].mean()),dpt=float((v[j]-v[0]).mean()),asteroid=float((v[j]-v[1]).mean()))
            table.append(f'|{sp}|{label(m)}|{full:.5f}|{v[j].mean():.5f}|{(v[j]-v[0]).mean():+.5f}|{(v[j]-v[1]).mean():+.5f}|not applicable|not applicable|')
            if j<2:continue
            q=st[m]=analyze(v[j]-v[j-2],ix)
            vals=' / '.join(f'{x:+.3f}' for x in q['receivers'])
            paired.append(f"|{sp}|{label(m)}|{fmt(q['S'])}|{fmt(q['X'])}|{fmt(q['M'])}|{vals}|not applicable|not applicable|")
    dec=judge(stats['OOD']['ASTEROIDFromRestore'])
    lines=['# E340 · DarkRoom Hard discovery-history transfer','',dec,'',*pre,'10,000 paired resamples in units of goals. 0 action mismatches among same-history pairs. Matrices are ordered as receiving rows and collection columns.','',*paired,'',*table,'','[All episodes and paired differences](E340/episodes.md) · [statistics](E340/statistics.json) · Fable limit [unverified]']
    assert len(jobs)==len(paths())==24
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',verdict=dec,stats=stats,totals=totals,audit=audits)
    report('E340',lines,dec,paths(),lambda:jobs)
    log('E340 '+dec)

def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not f.exists() for f in paths()):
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
    finalize('E340','E340')
    log('E340 verification and publishing complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not any(f.exists() for f in paths())
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        for k in keys:write(inp(*k),**bank(*k))
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError

