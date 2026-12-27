"""E348. Selected context persistence on independent Alchemy continuations."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from scarcity_public import solve,plan
from shape_publish import report,package
from alchemy_bound import codes
from alchemy_twins import SS,modeldir,training
from public_options import HOST,SSH,sync,ssh
from recovery_gpu import N,G,B,sources,flat
from continuity_rules import BASE,arms,assign
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess as sub,traceback,tempfile,ctypes as ct
D=out(348)
GPU=P/'continuity_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_alchemy_348'
PLAN=REPO/'research/protocols/20261222_alchemy_continuity.md'
SEEDS=(2039310000,2039320000)
ES,BS=2039340000,2039350000
keys=list(itertools.product((1,0),SS))

eq=np.testing.assert_array_equal
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E348-{SPLITS[d]}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in BASE]
def model(s,m):return modeldir(209,s)/(m+'.msgpack')
def log(msg):
    line=time.strftime('%F %T KST | E348 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f: print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    fs=[Path(__file__),PLAN,GPU,CODE,training(209),P/'shape_publish.py',P/'public_options.py',P/'alchemy_bound.py',
        P/'alchemy_recovery.py',P/'continuity_rules.py',P/'scarcity.cpp',P/'scarcity_public.py',P/'selection_gpu.py',P/'official_teacher.cpp',P/'recovery_gpu.py',ROOT/'deps/teacher177.so',P/'official_bank.py',P/'official_env.py',P/'parity_run.py',
        P/'alchemy_twins.py',P/'fixed_trial.py',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    for d,s in keys:
        fs.extend([inp(d,s),D/(SPLITS[d]+'.npz')])
        for m in BASE:
            f=model(s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(training(209))
            fs.extend([f,f.with_suffix('.json')])
    return dict(experiment_id='E348',baseline='DPT_U',comparison_suite='alchemy_continuity',
        comparison_variable='behavior_continuity',methods=BASE,arms={m:arms(m) for m in BASE},seeds=SS,
        eval_seed=[ES,ES+1],world_starts=SEEDS,permutation_seed=2039330000,bootstrap_seed=BS,
        K=10,H=20,groups=G,trials_per_split=B,retained_history=True,attempt=1,protocol=digest(PLAN),
        training_budget='E209 frozen 0 updates',tags=['E348','alchemy-continuity','icrl-comparison'],
        primary='OOD FM H-B and H-T, then H-R vs FM DPT ASTEROID',
        threshold=.5,expected=len(paths()),trigger='24 paired trajectory bundles',
        evaluation_protocol='48 mappings, two donors, 16 draws, 20 real actions in trial 10 after 180 transitions',
        template='paired intervals, donor means, local runs and episode curves',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(348):raise SystemExit(8)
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
            order=np.random.default_rng(2039330000+1000*d+i).permutation(N)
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
            write(inp(d,s),**bank,seed=s,split=sp,eval_seed=ES+d,helper=digest(P/"selection_gpu.py"),modelcode=digest(CODE),protocol=digest(PLAN),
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
    with (ROOT/'logs'/f'E348-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu continuity_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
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
    log(f'{SPLITS[d]} s{s} 4 policies complete')
def build(folder=D):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        lib=tmp+'/values.so'
        sub.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(P/'scarcity.cpp'),'-o',lib],check=True)
        fn=ct.CDLL(lib).scarcity
        fn.argtypes=[ct.c_int]+[ct.c_void_p]*5
        fn.restype=None
        return fn

def public_scores(w,z,d,s,fn):
    from alchemy_recovery import replay
    pre={k:v[sources('Same')[0]] for k,v in flat(w,False).items()}
    q=z['query']
    eq(q[::2],q[1::2])
    assert q.shape==(B,41) and z['tokens'].shape==(2,B,180,83)
    end=flat(w,True)
    idx=np.arange(B)[:,None]
    eq(q[:,:15].reshape(B,3,5),end['obs'][idx,end['stones'][:,0]])
    eq(np.rint((q[:,15:39:2]+1)*3),end['pots'][:,0])
    from scarcity_public import public_graph
    for tok,a,r,score in zip(z['tokens'],z['action'],z['reward'],z['score']):
        replay(pre,a.reshape(B,9,20),r.reshape(B,9,20))
        eq(tok[:,:,41:81].argmax(-1),a)
        np.testing.assert_allclose(tok[:,:,-1],r/15,atol=1e-6)
        eq(score,solve(fn,*public_graph(tok,q))[0])

def audit(k,w,fn):
    from alchemy_recovery import replay
    guard(True)
    d,s=k
    out={}
    end=flat(w,True)
    for m in BASE:
        with np.load(dst(d,s,m)) as f:z=dict(f)
        assert z['signature']==digest(inp(d,s)) and z['method']==m and z['seed']==s and z['split']==SPLITS[d]
        assert z['eval_seed']==ES+d and z['protocol']==digest(PLAN) and z['bank']==digest(D/(SPLITS[d]+'.npz'))
        assert str(z['target']) in ('a6000','v100') and int(z['device']) in ((3,1,2) if z['target']=='a6000' else (0,2,4,7,1,5,6))
        eq(w['world'],z['world'])
        if m=='DPT':
            ref=z
            public_scores(w,z,d,s,fn)
        else:
            for name in ('score','action','reward','uuid'):eq(z[name],ref[name])
        assert z['pi'].shape==(2,B,1 if m in BASE[:2] else 16,40)
        if m in BASE[2:]:assert z['z'].shape==(2,B,16,69) and np.isfinite(z['z']).all()
        for h in range(2):
            first,ids=assign(z['pi'][h],z['score'][h],ES+d,h)
            for arm in arms(m):
                act=z[arm+'_action'][h]
                eq(act[:,0],first[arm])
                eq(z[arm+'_index'][h],ids[arm])
                replay(end,act[:,None],z[arm+'_reward'][h,:,None])
            if m in BASE[2:]:
                eq(z['B_action'][h,:,:2],z['T_action'][h,:,:2])
                eq(z['B_action'][h,:,0],z['H_action'][h,:,0])
            same=z['U_action'][h,:,0]==z['R_action'][h,:,0]
            eq(z['U_action'][h,same],z['R_action'][h,same])
        for arm in arms(m):
            out[m+'_'+arm]=np.concatenate([z['reward'].reshape(2,B,9,20).sum(-1),z[arm+'_reward'].sum(-1,keepdims=True)],axis=-1).reshape(2,G,N,10)
    log(f'{SPLITS[d]} s{s} transitions, candidates and handoff verified')
    return out

def decision(st):
    def gate(names):
        for name in names:
            if st['OOD'][name]['hi']<.5:return 'below threshold'
        for name in names:
            v=st['OOD'][name]
            if v['mean']<.5 or min(v['lo'],*v['seeds'],st['ID'][name]['mean'])<=0:return 'on hold'
        return 'supported'
    first=gate(['FM_H-FM_B','FM_H-FM_T'])
    second='follow-up test not entered'
    if first=='supported':second='versus action selection '+gate(['FM_H-'+m+'_R' for m in ('FM','DPT','ASTEROID')])
    return 'keeping the selected FM hypothesis '+first+' · '+second

def publish(raws):
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    idx=np.random.default_rng(BS).integers(G,size=(10000,G))
    def stat(x):
        y=x.mean((0,1,3))
        lo,hi=np.percentile(y[idx].mean(1),[2.5,97.5])
        return dict(mean=float(y.mean()),lo=float(lo),hi=float(hi),seeds=x.mean((1,2,3)).tolist(),
                    DPT=float(x[:,0].mean()),ASTEROID=float(x[:,1].mean()))
    st={};episodes=[];pairs=[];summary=[];jobs=[];curves={}
    names=[m+'_'+arm for m in BASE for arm in arms(m)]
    for d,sp in enumerate(SPLITS):
        q=st[sp]={}
        vals={name:np.stack([raws[d,s][name] for s in SS]) for name in names}
        for name,v in vals.items():
            eq(v[...,:9],vals['DPT_U'][...,:9])
            q[name]=stat(v[...,9])
            y=curves[sp,name]=v.mean((1,2,3))
            summary.append(f'|{sp}|{name} [mixed · includes heuristic]|{y[:,9].mean():.5f}|{y.sum(1).mean():.5f}|—|—|')
            for seed,curve in zip([*SS,'mean'],[*y,y.mean(0)]):
                for h,x in enumerate(curve):
                    episodes.append(f'|{sp}|{name} [mixed · includes heuristic]|{seed}|{h+1}|{x:.5f}|—|—|{curve[:h+1].sum():.5f}|—|—|—|')
            for ref,t in vals.items():
                if ref!=name:q[name+'-'+ref]=stat(v[...,9]-t[...,9])
        for name,v in q.items():
            pairs.append(f"|{sp}|{name} [mixed · includes heuristic]|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in v['seeds'])+f"|{v['DPT']:.6f}|{v['ASTEROID']:.6f}|—|—|")
    dec=decision(st)
    write(D/'statistics.json',**st)
    header='|Split|Condition or paired difference|Episode-10 mean|95% interval|52 / 53 / 54|DPT collection|ASTEROID collection|Mean Cost|Episode violation rate|'
    (D/'episodes.md').write_text('\n'.join(['# E348 · All episodes','',rules,'','|Split|Policy|Seed|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|'+'---|'*11,*episodes])+'\n')
    (D/'contrasts.md').write_text('\n'.join(['# E348 · Paired differences in episode-10 mean and cumulative Return',dec,rules,'',header,'|'+'---|'*9,*pairs])+'\n')
    lines=['# E348 · Keeping the hypothesis in the last Alchemy episode','',dec,'',rules,'',
        'The primary contrasts are OOD FM H−B and H−T and, if passed, the differences between FM H and the three R. At least 0.5 points each. Since the same first 9 episodes are included, the cumulative difference equals the last-episode difference.',
        '[All episodes](E348/episodes.md) · [All paired differences](E348/contrasts.md) · [Statistics](E348/statistics.json)','',
        '|Split|Method|Episode-10 Return|Cumulative Return|Mean Cost|Episode violation rate|','|'+'---|'*6,*summary,'',header,'|'+'---|'*9,
        *[v for v in pairs if any('|FM_H-'+ref+' ' in v for ref in ('FM_B','FM_T','FM_R','DPT_R','ASTEROID_R','DPT_U','ASTEROID_U','Gaussian_H'))]]
    for name in names:
        m,arm=name.split('_')
        for j,s in enumerate(SS):
            rows=[dict(episode=i+1) for i in range(10)]
            for sp in SPLITS:
                y=curves[sp,name][j]
                for i,row in enumerate(rows):
                    row[sp+'/episode']=i+1
                    row[sp+'/return']=float(y[i])
                    row[sp+'/cumulative_return']=float(y[:i+1].sum())
                for ref in names:
                    if ref!=name:rows[-1][sp+'/delta_'+ref]=st[sp][name+'-'+ref]['seeds'][j]
            md,rr=package('E348','Alchemy continuity','DPT_U',name,s,rows,eval_seed=[ES,ES+1],K=10,H=20,retained_history=True,trials_per_split=B,rules=rules,intervention=arm,policy=m)
            md['job_type']='eval'
            md['config'].update(comparison_suite='alchemy_continuity',comparison_variable='behavior_continuity',training_budget='E209 frozen')
            jobs.append((md,rr))
    assert len(jobs)==42
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E348',lines,dec,paths(),lambda:jobs)
    log(dec)

def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(d,s,m).exists() for d,s in keys for m in BASE):
            ssh('umask 077; mkdir -p '+R)
            for f in [GPU,CODE,P/'recovery_gpu.py',P/'selection_gpu.py',P/'continuity_rules.py',P/'scarcity_public.py',P/'scarcity.cpp',P/'official_teacher.cpp']:upload(f)
        banks=[]
        for sp in SPLITS:
            with np.load(D/(sp+'.npz')) as z:banks.append(dict(z))
        fn=build()
        def run(k):
            worker(k)
            return audit(k,banks[k[0]],fn)
        with ThreadPoolExecutor(6) as pool:
            results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E348-*.npz'))==set(paths())
        publish(results)
    assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=360,check=True)
    except sub.SubprocessError:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E348','E348')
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
