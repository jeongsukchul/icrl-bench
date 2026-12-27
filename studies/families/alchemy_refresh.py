"""E349. Causal within-trial latent refresh on independent Alchemy continuations."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes
from alchemy_twins import SS,modeldir,training
from public_options import HOST,SSH,sync,ssh
from recovery_gpu import N,G,B,sources,flat
from refresh_rules import BASE,arms,surprises,metrics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess as sub,traceback,tempfile,ctypes as ct
D=out(349)
GPU=P/'refresh_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_alchemy_349'
PLAN=REPO/'research/protocols/20261222_alchemy_refresh.md'
SEEDS=(2039410000,2039420000)
ES,BS=2039440000,2039450000
keys=list(itertools.product((1,0),SS))

eq=np.testing.assert_array_equal
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E349-{SPLITS[d]}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in BASE]
def model(s,m):return modeldir(209,s)/(m+'.msgpack')
def log(msg):
    line=time.strftime('%F %T KST | E349 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f: print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    fs=[Path(__file__),PLAN,GPU,CODE,training(209),P/'shape_publish.py',P/'public_options.py',P/'alchemy_bound.py',
        P/'alchemy_recovery.py',P/'refresh_rules.py',P/'selection_gpu.py',P/'official_teacher.cpp',P/'recovery_gpu.py',ROOT/'deps/teacher177.so',P/'official_bank.py',P/'official_env.py',P/'parity_run.py',
        P/'alchemy_twins.py',P/'fixed_trial.py',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    for d,s in keys:
        fs.extend([inp(d,s),D/(SPLITS[d]+'.npz')])
        for m in BASE:
            f=model(s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(training(209))
            fs.extend([f,f.with_suffix('.json')])
    return dict(experiment_id='E349',baseline='DPT_U',comparison_suite='alchemy_refresh',
        comparison_variable='behavior_refresh',methods=BASE,arms={m:arms(m) for m in BASE},seeds=SS,
        eval_seed=[ES,ES+1],world_starts=SEEDS,permutation_seed=2039430000,bootstrap_seed=BS,
        K=10,H=20,groups=G,trials_per_split=B,retained_history=True,attempt=1,protocol=digest(PLAN),
        training_budget='E209 frozen 0 updates',tags=['E349','alchemy-refresh','icrl-comparison'],
        primary='OOD FM F-U last trial and reference sensitivity bound',
        threshold=.5,expected=len(paths()),trigger='24 paired trajectory bundles',
        evaluation_protocol='48 mappings, two donors, 16 draws, 20 real actions in trial 10 after 180 transitions',
        template='paired intervals, donor means, local runs and episode curves',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(349):raise SystemExit(8)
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
            order=np.random.default_rng(2039430000+1000*d+i).permutation(N)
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
    with (ROOT/'logs'/f'E349-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu refresh_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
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
def audit(k,w):
    from alchemy_recovery import replay
    guard(True)
    d,s=k
    out={}
    end=flat(w,True)
    pre={key:v[sources('Same')[0]] for key,v in flat(w,False).items()}
    for m in BASE:
        with np.load(dst(d,s,m)) as f:z=dict(f)
        assert z['signature']==digest(inp(d,s)) and z['method']==m and z['seed']==s and z['split']==SPLITS[d]
        assert z['eval_seed']==ES+d and z['protocol']==digest(PLAN) and z['bank']==digest(D/(SPLITS[d]+'.npz'))
        assert str(z['target']) in ('a6000','v100') and int(z['device']) in ((3,1,2) if z['target']=='a6000' else (0,2,4,7,1,5,6))
        eq(w['world'],z['world'])
        if m=='DPT':
            ref=z
            for h,tok in enumerate(z['tokens']):
                replay(pre,z['action'][h].reshape(B,9,20),z['reward'][h].reshape(B,9,20))
                assert tok.shape==(B,180,83)
                eq(tok[:, :,41:81].argmax(-1),z['action'][h])
                np.testing.assert_allclose(tok[:,:,-1],z['reward'][h]/15,atol=1e-6)
        else:
            for name in ('action','reward','uuid'):eq(z[name],ref[name])
        assert z['query'].shape==(2,B,20,41)
        assert z['fixed'].shape==(2,B,20,40)
        tol=32*np.finfo(np.float32).eps
        np.testing.assert_allclose(z['fixed'][:,:,0],z['fresh'][:,:,0],atol=tol,rtol=0)
        if m in BASE[:2]:
            np.testing.assert_allclose(z['fixed'],z['fresh'],atol=tol,rtol=0)
            eq(z['fresh'],z['without_latent'])
        else:
            eq(z['U_action'][:,:,0],z['F_action'][:,:,0])
        for h in range(2):
            eq(z['event'][h],surprises(ref['tokens'][h],z['query'][h],z['U_action'][h]))
            for arm in arms(m):
                replay(end,z[arm+'_action'][h,:,None],z[arm+'_reward'][h,:,None])
        for arm in arms(m):
            out[m+'_'+arm]=np.concatenate([z['reward'].reshape(2,B,9,20).sum(-1),z[arm+'_reward'].sum(-1,keepdims=True)],axis=-1).reshape(2,G,N,10)
        for key,v in metrics(z,m).items():out[m+'/'+key]=v.reshape(2,G,N)
    log(f'{SPLITS[d]} s{s} transitions, first action, reactions and probabilities verified')
    return out

def decision(st):
    v=st['OOD']['FM_F-FM_U']
    if v['hi']<.5:effect='below threshold'
    elif v['mean']>=.5 and min(v['lo'],*v['seeds'],st['ID']['FM_F-FM_U']['mean'])>0:effect='supported'
    else:effect='on hold'
    bound=st['OOD']['FM/bound']
    scope='upper bound below threshold' if bound['hi']<.5 else 'cannot be excluded by the upper bound alone'
    return 'FM within-episode update '+effect+' · '+scope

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
        for key in raws[d,SS[0]]:
            if '/' in key:q[key]=stat(np.stack([raws[d,s][key] for s in SS]))
        for name,v in q.items():
            if '/' in name:continue
            pairs.append(f"|{sp}|{name} [mixed · includes heuristic]|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in v['seeds'])+f"|{v['DPT']:.6f}|{v['ASTEROID']:.6f}|—|—|")
    dec=decision(st)
    write(D/'statistics.json',**st)
    header='|Split|Condition or paired difference|Episode-10 mean|95% interval|52 / 53 / 54|DPT collection|ASTEROID collection|Mean Cost|Episode violation rate|'
    (D/'episodes.md').write_text('\n'.join(['# E349 · All episodes','',rules,'','|Split|Policy|Seed|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|'+'---|'*11,*episodes])+'\n')
    (D/'contrasts.md').write_text('\n'.join(['# E349 · Paired differences in episode-10 mean and cumulative Return',dec,rules,'',header,'|'+'---|'*9,*pairs])+'\n')
    diag=['# E349 · Sensitivity of the fixed path',dec,rules,'','|Split|Metric|Mean|95% interval|Seeds 52/53/54|DPT collection|ASTEROID collection|','|'+'---|'*7]
    for sp,v in st.items():
        for k,t in v.items():
            if '/' in k:
                diag.append(f"|{sp}|{k} [mixed · includes heuristic]|{t['mean']:.8f}|[{t['lo']:.8f},{t['hi']:.8f}]|"+' / '.join(f'{x:.8f}' for x in t['seeds'])+f"|{t['DPT']:.8f}|{t['ASTEROID']:.8f}|")
    (D/'sensitivity.md').write_text('\n'.join(diag)+'\n')
    lines=['# E349 · Within-episode hypothesis update in Alchemy','',dec,'','Verification correction · an absolute tolerance of 32×float32 eps is applied only to same-input probability differences on the V100. The tiny TV of the direct-policy ID is treated as numerical error. First actions match; the raw data and pre-registered verdict thresholds are unchanged.',rules,'',
        'The primary contrast is OOD FM F−U at 0.5 points. [Path sensitivity](E349/sensitivity.md) Since the same first 9 episodes are included, the cumulative difference equals the last-episode difference.',
        '[All episodes](E349/episodes.md) · [All paired differences](E349/contrasts.md) · [Statistics](E349/statistics.json)','',
        '|Split|Method|Episode-10 Return|Cumulative Return|Mean Cost|Episode violation rate|','|'+'---|'*6,*summary,'',header,'|'+'---|'*9,
        *[v for v in pairs if '|FM_F-' in v or '|Gaussian_F-Gaussian_U ' in v]]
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
                if arm=='U':
                    for k,t in st[sp].items():
                        if k.startswith(m+'/'):rows[-1][sp+'/'+k.split('/')[1]]=t['seeds'][j]
            md,rr=package('E349','Alchemy refresh','DPT_U',name,s,rows,eval_seed=[ES,ES+1],K=10,H=20,retained_history=True,trials_per_split=B,rules=rules,intervention=arm,policy=m)
            md['job_type']='eval'
            md['config'].update(comparison_suite='alchemy_refresh',comparison_variable='behavior_refresh',training_budget='E209 frozen')
            jobs.append((md,rr))
    assert len(jobs)==18
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E349',lines,dec,paths(),lambda:jobs)
    log(dec)

def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(d,s,m).exists() for d,s in keys for m in BASE):
            ssh('umask 077; mkdir -p '+R)
            for f in [GPU,CODE,P/'recovery_gpu.py',P/'selection_gpu.py',P/'refresh_rules.py']:upload(f)
        banks=[]
        for sp in SPLITS:
            with np.load(D/(sp+'.npz')) as z:banks.append(dict(z))
        def run(k):
            worker(k)
            return audit(k,banks[k[0]])
        with ThreadPoolExecutor(6) as pool:
            results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E349-*.npz'))==set(paths())
        publish(results)
    assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=360,check=True)
    except sub.SubprocessError:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E349','E349')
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
