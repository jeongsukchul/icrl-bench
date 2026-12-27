"""E343. Paired action probabilities before the current public histories diverge."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes
from alchemy_twins import SS,modeldir,training
from public_options import HOST,SSH,sync,ssh
from recovery_gpu import BASE,ARMS,N,G,B,arms,sources,flat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess as sub,traceback,tempfile,ctypes as ct
D=out(343)
GPU=P/'routing_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_alchemy_343'
PLAN=REPO/'research/protocols/20261222_alchemy_routing.md'
SEEDS=(2038810000,2038820000)
ES,BS=2038840000,2038850000
keys=list(itertools.product((1,0),SS))

eq=np.testing.assert_array_equal
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E343-{SPLITS[d]}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def cell(d,s):return raw(343,s,'Q',SPLITS[d])
def paths():return [dst(d,s,m) for d,s in keys for m in BASE]+[cell(*c) for c in keys]
def model(s,m):return modeldir(209,s)/(m+'.msgpack')
def log(msg):
    line=time.strftime('%F %T KST | E343 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f: print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    fs=[Path(__file__),PLAN,GPU,CODE,training(209),P/'shape_publish.py',P/'public_options.py',P/'alchemy_bound.py',
        P/'choice_values.cpp',P/'official_teacher.cpp',P/'recovery_gpu.py',ROOT/'deps/teacher177.so',P/'official_bank.py',P/'official_env.py',P/'parity_run.py',
        P/'alchemy_twins.py',P/'fixed_trial.py',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    for d,s in keys:
        fs.extend([inp(d,s),D/(SPLITS[d]+'.npz')])
        for m in BASE:
            f=model(s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(training(209))
            fs.extend([f,f.with_suffix('.json')])
    return dict(experiment_id='E343',baseline='DPT',comparison_suite='alchemy_routing',
        comparison_variable='matched_rule_value',methods=BASE,arms=['normal','swap_z'],seeds=SS,
        eval_seed=[ES,ES+1],world_starts=SEEDS,permutation_seed=2038830000,bootstrap_seed=BS,
        K=10,H=20,groups=G,trials_per_split=B,retained_history=True,attempt=1,protocol=digest(PLAN),
        training_budget='E209 frozen 0 updates',tags=['E343','alchemy-routing','icrl-comparison'],
        primary='OOD FM Z after opportunity lower >= 0.50',
        threshold=.05,expected=len(paths()),trigger='42 policy probability tables and six Q tables',
        evaluation_protocol='48 signed mappings, paired trial 10, nine trials of public feedback',
        template='paired intervals, donor means, local runs and diagnostic controls',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(343):raise SystemExit(8)
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)
def prepare():
    from official_bank import native,tables,al
    cs=al.possible_constraints()
    graph=al.graph_distr
    weights=graph(cs)
    al.possible_constraints=lambda:cs
    al.graph_distr=lambda x:weights if x is cs else graph(x)
    for d,sp in enumerate(SPLITS):
        level='rotation_and_'+('bottleneck3' if d else 'random_bottleneck')
        records=[]
        for i in range(G):
            guard()
            source=SEEDS[d]+2*i
            a,b=[tables(native(level,source+j)) for j in range(2)]
            z,m=codes(a)
            order=np.random.default_rng(2038830000+1000*d+i).permutation(N)
            assert len(np.unique(a['obs'][:8],axis=0))==8
            row=dict(world=z[order],moves=m[order],obs=a['obs'],pay=a['pay'],order=order,source=source)
            for name in ('stones','pots'):
                row[name]=np.stack([a[name][:9],b[name][:9]])[None]
                row['end_'+name]=a[name][None,None,9]
            records.append(row)
        bank={k:np.stack([r[k] for r in records]) for k in records[0]}
        file=D/(sp+'.npz')
        write(file,**bank)
        for s in SS:
            write(inp(d,s),**bank,seed=s,split=sp,eval_seed=ES+d,modelcode=digest(CODE),protocol=digest(PLAN),
                bank=digest(file),**{m:np.frombuffer(model(s,m).read_bytes(),np.uint8) for m in BASE})
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(k):
    d,s=k
    guard()
    if all(dst(d,s,m).exists() for m in BASE):return
    src=inp(d,s)
    sig=digest(src)
    uploaded=False
    with (ROOT/'logs'/f'E343-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu routing_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
                else:args=[sys.executable,'-Bu',str(GPU),str(src),str(dest(d,s)),sig,'v100']
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
            if v.returncode!=75:break
            time.sleep(8)
        v.check_returncode()
    if rem:
        for m in BASE:
            f=dst(d,s,m)
            if f.exists():continue
            sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+R+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    log(f'E343 {SPLITS[d]} s{s} 7 methods complete')
def carrier(w,z):
    a=z['action'];r=z['reward']
    assert a.shape==r.shape==(B,200) and np.isin(a,np.arange(40)).all()
    eq(a[::2,180:],a[1::2,180:])
    idx=np.arange(B)
    rows=np.arange(G).repeat(N)
    mov=w['moves'].reshape(B,8,6)
    states=[]
    for k in range(10):
        x=(w['stones'][:,0,1,k] if k<9 else w['end_stones'][:,0,0])[rows].copy()
        pots=(w['pots'][:,0,1,k] if k<9 else w['end_pots'][:,0,0])[rows]
        left=np.ones_like(pots)
        for t in range(20):
            if k==9:states.append(np.column_stack((x,left)))
            act=a[:,k*20+t]
            use=np.flatnonzero(act)
            i,c=np.divmod(act[use]-1,13)
            v=x[use,i]
            assert (v<8).all()
            give=c==0
            y=np.zeros(B,int)
            y[use[give]]=w['pay'][rows[use[give]],v[give]]
            eq(r[:,k*20+t],y)
            x[use[give],i[give]]=8
            row=use[~give];col=c[~give]-1
            assert left[row,col].all()
            x[row,i[~give]]=mov[row,v[~give],pots[row,col]]
            left[row,col]=0
    state=np.stack(states,1)
    eq(state,z['states'])
    # Within a chemistry pair only the stone positions can reveal a different transition.
    shared=np.logical_and.accumulate((state[::2]==state[1::2]).all(2),axis=1)
    assert shared[:,0].all()
    # Different prefix actions alone certify different histories. Verify identical actions by replay.
    diff=(a[::2,:180]!=a[1::2,:180]).any(1)|(r[::2,:180]!=r[1::2,:180]).any(1)
    if not diff.all():
        for l in 2*np.flatnonzero(~diff):
            for k in range(9):
                x=np.stack([w['stones'][l//N,0,1,k]]*2)
                for t in range(19):
                    cmd=a[l,k*20+t]
                    if not cmd:continue
                    i,c=divmod(int(cmd)-1,13)
                    if c:
                        color=w['pots'][l//N,0,1,k,c-1]
                        x[:,i]=mov[l:l+2,x[0,i],color]
                        if x[0,i]!=x[1,i]:diff[l//2]=True;break
                if diff[l//2]:break
    return state,shared,diff

def build():
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        lib=tmp+'/values.so'
        sub.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(P/'choice_values.cpp'),'-o',lib],check=True)
        fn=ct.CDLL(lib).values
        fn.argtypes=[ct.c_int]+[ct.c_void_p]*5
        fn.restype=None
        return fn

def table(d,s,w,st,fn,z):
    from official_env import labels
    path=cell(d,s)
    moves=w['moves'].reshape(B,8,6);pay=w['pay'].repeat(N,0)
    pots=w['end_pots'].reshape(G,1,12).repeat(N,0)
    if not path.exists():
        arr=[np.ascontiguousarray(v,np.int32) for v in (moves,pay,pots,st)]
        assert arr[3].shape==(B,20,15) and np.isin(moves,np.arange(8)).all() and np.isin(pots,np.arange(6)).all()
        q=np.full((B,20,40),-100,np.int32)
        for j in range(0,B,96):
            guard()
            fn(96,*[v[j:j+96].ctypes.data for v in [*arr,q]])
        write(path,q=q.astype(np.int16),signature=digest(dst(d,s,'DPT')),protocol=digest(PLAN))
    with np.load(path) as f:
        assert f['signature']==digest(dst(d,s,'DPT')) and f['protocol']==digest(PLAN)
        q=f['q'].astype(np.int32)
    valid=st[:,:,:3,None]<8
    allowed=valid&np.pad(st[:,:,None,3:]>0,((0,0),(0,0),(0,0),(1,0)),constant_values=True)
    legal=np.pad(allowed.reshape(B,20,39),((0,0),(0,0),(1,0)),constant_values=True)
    eq(legal,q!=-100)
    v=q.max(2)
    eq(v,labels(dict(moves=moves,pay=pay,pots=pots),st[:,None])[1][:,0])
    chosen=np.take_along_axis(q,z['action'][:,180:,None],2)[:,:,0]
    eq(chosen,z['reward'][:,180:]+np.pad(v[:,1:],((0,0),(0,1))))
    return q,legal

def effects(p,q,take,diff):
    # Rows are direct L and R. Switching z maps LL→LR and RR→RL.
    ll,lr=p[::2,:,0],p[::2,:,1]
    rr,rl=p[1::2,:,0],p[1::2,:,1]
    dq=q[::2]-q[1::2]
    def avg(x):return ((x*take).sum(1)/take.sum(1)).reshape(G,N//2)
    def score(x):return avg((x*dq).sum(2))
    z=score((ll-lr+rl-rr)/4)
    read=score((ll+lr-rl-rr)/4)
    both=score((ll-rr)/2)
    np.testing.assert_allclose(both,z+read,atol=1.e-9,rtol=0)
    legal=q[::2]!=-100
    op=avg((np.where(legal,dq,-999).max(2)-np.where(legal,dq,999).min(2))*.5*diff[:,None])
    tv=avg((np.abs(ll-lr)+np.abs(rl-rr)).sum(2)/4)
    assert all((np.abs(y)<=op+1.e-4).all() for y in (z,read,both))
    return dict(Z=z,Read=read,Both=both,O=op,TVz=tv,queries=take.sum(1).reshape(G,N//2))

def audit(k,w,fn):
    guard(True)
    d,s=k
    result={}
    for m in BASE:
        with np.load(dst(d,s,m)) as f:z=dict(f)
        assert z['signature']==digest(inp(d,s)) and z['method']==m and z['seed']==s and z['split']==SPLITS[d]
        assert z['eval_seed']==ES+d and z['protocol']==digest(PLAN) and z['bank']==digest(D/(SPLITS[d]+'.npz'))
        assert str(z['target']) in ('a6000','v100') and int(z['device']) in ((3,1,2) if z['target']=='a6000' else (0,2,4,7,1,5,6))
        eq(w['world'],z['world'])
        if m=='DPT':
            ref=z;st,shared,diff=carrier(w,z)
            q,legal=table(d,s,w,st,fn,z)
        else:
            for name in ('action','states','reward','uuid'):eq(z[name],ref[name])
        p=z['prob'].astype(float)
        assert p.shape==(B,20,2,40) and np.isfinite(p).all() and p.min()>=0
        assert not np.any(p.transpose(0,1,3,2)[~legal])
        np.testing.assert_allclose(p.sum(-1),1,atol=1.e-6)
        if m in BASE[:3]:eq(p[:,:,0],p[:,:,1])
        result[m]=effects(p,q,shared,diff)
    log(f'{SPLITS[d]} s{s} action, transition, Q and path contrasts complete')
    return result

def decision(st):
    z=st['OOD']['FM/Z']
    if st['OOD']['FM/O']['lo']<.50:return 'on hold · too few opportunities for rule-dependent action-value differences'
    if z['hi']<.05:return 'below threshold · per-rule action-value improvement of the FM estimated path is under the practical threshold'
    if z['mean']>=.05 and min(z['lo'],*z['seeds'],st['ID']['FM/Z']['mean'])>0:
        return 'candidate · per-rule action-value improvement of the FM estimated path'
    return 'on hold · value of the FM estimated path uncertain'

def publish(raws):
    ix=np.random.default_rng(BS).integers(G,size=(10000,G))
    def stat(x):
        y=x.mean((0,2))
        lo,hi=np.percentile(y[ix].mean(1),[2.5,97.5])
        return dict(mean=float(y.mean()),lo=float(lo),hi=float(hi),seeds=x.mean((1,2)).tolist(),
            DPT=float(x[:,:,::2].mean()),ASTEROID=float(x[:,:,1::2].mean()))
    st={};brief=[];pairs=[];jobs=[]
    for d,sp in enumerate(SPLITS):
        q=st[sp]={}
        vals={m:{k:np.stack([raws[d,s][m][k] for s in SS]) for k in raws[d,SS[0]][m]} for m in BASE}
        for m in BASE:
            for k,x in vals[m].items():
                if k in ('Z','TVz') and m in BASE[:3]:continue
                q[m+'/'+k]=stat(x)
                if k not in ('Z','Read','Both'):continue
                for ref in ('DPT','ASTEROID','FM'):
                    if ref!=m and (k!='Z' or ref=='FM'):q[m+'-'+ref+'/'+k]=stat(x-vals[ref][k])
            def fmt(k):
                a=q.get(m+'/'+k)
                return f"{a['mean']:+.6f} [{a['lo']:+.6f}, {a['hi']:+.6f}]" if a else 'not applicable'
            brief.append('|'+sp+'|'+m+' [mixed · includes heuristic]|'+'|'.join(map(fmt,['Z','Read','Both','TVz','O','queries']))+'|')
        for name,v in q.items():
            pairs.append(f"|{sp}|{name}|{v['mean']:.7f}|[{v['lo']:.7f}, {v['hi']:.7f}]|"+' / '.join(f'{x:.7f}' for x in v['seeds'])+f"|{v['DPT']:.7f}|{v['ASTEROID']:.7f}|")
    dec=decision(st)
    write(D/'statistics.json',**st)
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    text='Offline diagnostic. Paired 95% intervals from 10,000 resamples of 64 groups. This is the local value on common queries of episode 10; the cumulative rollout effect was not measured. Z·TVz are not applicable to direct policies.'
    (D/'contrasts.md').write_text('\n'.join(['# E343 · Paired statistics and per-collector means',dec,rules,text,'','|Split|Contrast|Mean|Interval|52 / 53 / 54|DPT collection|ASTEROID collection|','|---|---|---|---|---|---|---|',*pairs])+'\n')
    lines=['# E343 · Per-rule action value before paths diverge in Alchemy','',dec,'',rules,'',text,
        'OOD O lower bound 0.50, FM Z practical threshold 0.05. [Seeds and paired differences](E343/contrasts.md) · [Statistics](E343/statistics.json)','',
        '|Split|Method|Z|Read|Both|TVz|O|Queries|','|---|---|---|---|---|---|---|---|',*brief]
    for m in BASE:
        for i,s in enumerate(SS):
            row={sp+'/'+k:v['seeds'][i] for sp in SPLITS for name,v in st[sp].items() for method,k in [name.split('/')] if method==m}
            row['diagnostic_step']=1
            md,rr=package('E343','Alchemy routing','DPT',m,s,[row],eval_seed=[ES,ES+1],K=10,H=20,
                retained_history=True,trials_per_split=B,rules=rules,intervention='paired histories',policy=m)
            md['config'].update(comparison_suite='alchemy_routing',comparison_variable='matched_rule_value',training_budget='E209 frozen')
            jobs.append((md,rr))
    assert len(jobs)==21
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E343',lines,dec,paths(),lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(d,s,m).exists() for d,s in keys for m in BASE):
            ssh('umask 077; mkdir -p '+R)
            for f in [GPU,CODE,P/'recovery_gpu.py']:upload(f)
        banks=[]
        for sp in SPLITS:
            with np.load(D/(sp+'.npz')) as z:banks.append(dict(z))
        fn=build()
        def run(k):
            worker(k)
            return audit(k,banks[k[0]],fn)
        with ThreadPoolExecutor(6) as pool:results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E343-*.npz'))==set(paths())
        publish(results)
    assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=360,check=True)
    except sub.SubprocessError:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E343','E343')
    log('publication complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not any(f.exists() for f in paths())
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        prepare()
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
