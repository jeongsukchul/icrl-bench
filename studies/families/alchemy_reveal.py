"""E350. Causal within-trial latent reveal on independent Alchemy continuations."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes
from alchemy_twins import SS,modeldir,training
from public_options import HOST,SSH,sync,ssh
from recovery_gpu import N,G,B,sources,flat
from reveal_rules import BASE,arms,match,metrics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess as sub,traceback,tempfile,ctypes as ct
D=out(350)
GPU=P/'reveal_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_alchemy_350'
PLAN=REPO/'research/protocols/20261222_alchemy_reveal.md'
SEEDS=(2039510000,2039520000)
ES,BS=2039540000,2039550000
keys=list(itertools.product((1,0),SS))

eq=np.testing.assert_array_equal
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E350-{SPLITS[d]}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in BASE]
def model(s,m):return modeldir(209,s)/(m+'.msgpack')
def log(msg):
    line=time.strftime('%F %T KST | E350 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f: print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    fs=[Path(__file__),PLAN,GPU,CODE,training(209),P/'shape_publish.py',P/'public_options.py',P/'alchemy_bound.py',
        P/'alchemy_recovery.py',P/'reveal_rules.py',P/'official_teacher.cpp',P/'recovery_gpu.py',ROOT/'deps/teacher177.so',P/'official_bank.py',P/'official_env.py',P/'parity_run.py',
        P/'alchemy_twins.py',P/'fixed_trial.py',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    for d,s in keys:
        fs.extend([inp(d,s),D/(SPLITS[d]+'.npz')])
        for m in BASE:
            f=model(s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(training(209))
            fs.extend([f,f.with_suffix('.json')])
    return dict(experiment_id='E350',baseline='DPT_Same',comparison_suite='alchemy_reveal',
        comparison_variable='matched_revelation',methods=BASE,arms={m:arms(m) for m in BASE},seeds=SS,
        eval_seed=[ES,ES+1],world_starts=SEEDS,permutation_seed=2039530000,bootstrap_seed=BS,
        K=3,H=20,groups=G,trials_per_split=B,retained_history=True,attempt=1,protocol=digest(PLAN),
        training_budget='E209 frozen 0 updates',tags=['E350','alchemy-reveal','icrl-comparison'],
        primary='OOD FM Same-Z trial 3 conditional on diverged public history',
        threshold=.5,expected=len(paths()),trigger='24 paired trajectory bundles',
        evaluation_protocol='48 mappings, two donors, one sample per step, 20 actions in trial 3 after 40 public transitions',
        template='paired intervals, donor means, local runs and episode curves',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(350):raise SystemExit(8)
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
    previous=set()
    for i in range(342,350):
        for split in SPLITS:
            file=out(i)/(split+'.npz')
            if file.exists():
                with np.load(file) as prev:
                    if 'source' in prev:previous.update(np.asarray(prev['source']).ravel().tolist())
    for d,sp in enumerate(SPLITS):
        level='rotation_and_'+('bottleneck3' if d else 'random_bottleneck')
        records=[]
        for i in range(G):
            guard()
            source=SEEDS[d]+2*i
            assert {source,source+1}.isdisjoint(previous)
            a,b=[tables(native(level,source+j)) for j in range(2)]
            z,m=codes(a)
            order=np.random.default_rng(2039530000+1000*d+i).permutation(N)
            assert len(np.unique(a['obs'][:8],axis=0))==8
            row=dict(world=z[order],moves=m[order],obs=a['obs'],pay=a['pay'],order=order,source=source)
            for name in ('stones','pots'):
                row[name]=np.stack([a[name][:9],b[name][:9]])[None]
                row['end_'+name]=a[name][None,None,2]
            records.append(row)
        bank={k:np.stack([r[k] for r in records]) for k in records[0]}
        file=D/(sp+'.npz')
        write(file,**bank)
        for s in SS:
            write(inp(d,s),**bank,seed=s,split=sp,eval_seed=ES+d,helper=digest(P/"reveal_rules.py"),modelcode=digest(CODE),protocol=digest(PLAN),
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
    with (ROOT/'logs'/f'E350-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu reveal_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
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
    pre={k:np.repeat(w[k][:,0,1,:2],N,axis=0) for k in ('stones','pots')}
    pre.update(moves=w['moves'].reshape(B,8,6),pay=end['pay'])
    tol=32*np.finfo(np.float32).eps
    for m in BASE:
        with np.load(dst(d,s,m)) as f:z=dict(f)
        assert z['signature']==digest(inp(d,s)) and z['method']==m and z['seed']==s and z['split']==SPLITS[d]
        assert z['eval_seed']==ES+d and z['protocol']==digest(PLAN) and z['bank']==digest(D/(SPLITS[d]+'.npz'))
        assert str(z['target']) in ('a6000','v100') and int(z['device']) in ((3,1,2) if z['target']=='a6000' else (0,2,4,7,1,5,6))
        eq(w['world'],z['world'])
        if m=='DPT':
            ref=z
            prior=[]
            for h,tok in enumerate(z['tokens']):
                assert tok.shape==(B,40,83) and np.isfinite(tok).all()
                act=tok[:,:,41:81].argmax(-1).reshape(B,2,20)
                rew=np.rint(tok[:,:,-1].reshape(B,2,20)*15).astype(int)
                replay(pre,act,rew)
                prior.append(rew.sum(-1))
                idx,flag=match(tok)
                eq(idx,z['partner'][h]);eq(flag,z['diverged'][h])
                eq(np.sort(idx),np.arange(B));eq(idx//N,np.arange(B)//N)
                eq(tok[:,:20],tok[idx,:20])
                first=(tok!=tok[idx]).any(-1).argmax(-1)
                rr=np.where(flag)[0]
                assert (first[rr]>20).all()
                assert np.all((tok[rr,first[rr],:41]!=tok[idx[rr],first[rr],:41]).any(-1))
        else:
            for name in ('partner','diverged','uuid'):eq(z[name],ref[name])
        for arm in arms(m):
            a=z[arm+'_action'];r=z[arm+'_reward']
            assert a.shape==r.shape==(2,B,20) and z[arm+'_prob'].shape==(2,B,40)
            for h in range(2):
                replay(end,a[h,:,None],r[h,:,None])
                ix=z['partner'][h]
                if arm=='Both':
                    np.testing.assert_allclose(z['Both_prob'][h],z['Same_prob'][h,ix],rtol=0,atol=tol)
                    eq(a[h,:,0],z['Same_action'][h,ix,0])
                if m in BASE[2:]:
                    alt=ix if arm in ('Both','Z') else np.arange(B)
                    np.testing.assert_allclose(z[arm+'_z'][h],z['Same_z'][h,alt],atol=tol,rtol=0)
            eq(a[~z['diverged']],z['Same_action'][~z['diverged']])
            out[m+'_'+arm]=np.concatenate([np.stack(prior),r.sum(-1,keepdims=True)],-1).reshape(2,G,N,3)
        for key,v in metrics(z,m,w['world']).items():
            assert np.isfinite(v).all()
            out[m+'/'+key]=v.reshape(2,G,N)
    log(f'{SPLITS[d]} s{s} public history, swaps, reactions and paths verified')
    return out

def decision(st):
    v=st['OOD']['FM/conditional_Z']
    if any(not st[sp]['FM/conditional_Z']['support'] for sp in SPLITS):effect='on hold'
    elif v['hi']<.5:effect='below threshold'
    elif v['mean']>=.5 and min(v['lo'],*v['seeds'],st['ID']['FM/conditional_Z']['mean'])>0:effect='supported'
    else:effect='on hold'
    return 'FM initial rule-branch estimator path '+effect

def publish(raws):
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    idx=np.random.default_rng(BS).integers(G,size=(10000,G))
    def stat(x,weight=None):
        w=np.ones(x.shape) if weight is None else weight.astype(float)
        num=x*w
        def ratio(a,b):
            return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=b>0)
        def avg(axis):return ratio(num.sum(axis),w.sum(axis))
        a,b=[v.sum((0,1,3)) for v in (num,w)]
        n=int((b>0).sum())
        assert n and w.sum((1,2,3)).min()>0 and w.sum((0,2,3)).min()>0, 'support missing for an entire stratum'
        draws=ratio(a[idx].sum(1),b[idx].sum(1))
        lo,hi=np.nanpercentile(draws,[2.5,97.5])
        return dict(mean=float(num.sum()/w.sum()),lo=float(lo),hi=float(hi),seeds=avg((1,2,3)).tolist(),
                    DPT=float(avg((0,2,3))[0]),ASTEROID=float(avg((0,2,3))[1]),
                    count=int(w.sum()),groups=n,support=bool(n>=32))
    st={};episodes=[];pairs=[];summary=[];jobs=[];curves={}
    names=[m+'_'+arm for m in BASE for arm in arms(m)]
    for d,sp in enumerate(SPLITS):
        q=st[sp]={}
        vals={name:np.stack([raws[d,s][name] for s in SS]) for name in names}
        for name,v in vals.items():
            eq(v[...,:2],vals['DPT_Same'][...,:2])
            q[name]=stat(v[...,2])
            y=curves[sp,name]=v.mean((1,2,3))
            summary.append(f'|{sp}|{name} [mixed · includes heuristic]|{y[:,2].mean():.5f}|{y.sum(1).mean():.5f}|—|—|')
            for seed,curve in zip([*SS,'mean'],[*y,y.mean(0)]):
                for h,x in enumerate(curve):
                    episodes.append(f'|{sp}|{name} [mixed · includes heuristic]|{seed}|{h+1}|{x:.5f}|—|—|{curve[:h+1].sum():.5f}|—|—|—|')
            for ref,t in vals.items():
                if ref!=name:q[name+'-'+ref]=stat(v[...,2]-t[...,2])
        for key in raws[d,SS[0]]:
            if '/' in key:
                x=np.stack([raws[d,s][key] for s in SS])
                use=np.stack([raws[d,s]['DPT/rate'] for s in SS])
                q[key]=stat(x,None if key.endswith('/rate') else use)
        for m in BASE:
            for arm in arms(m):
                q[m+'/score_'+arm]=stat(vals[m+'_'+arm][...,2],use)
            for ref in BASE:
                if m!=ref:
                    q[m+'/vs_'+ref]=stat(vals[m+'_Same'][...,2]-vals[ref+'_Same'][...,2],use)
        for name,v in q.items():
            if '/' in name:continue
            pairs.append(f"|{sp}|{name} [mixed · includes heuristic]|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in v['seeds'])+f"|{v['DPT']:.6f}|{v['ASTEROID']:.6f}|—|—|")
    dec=decision(st)
    write(D/'statistics.json',**st)
    header='|Split|Condition or paired difference|Episode-3 mean|95% interval|52 / 53 / 54|DPT collection|ASTEROID collection|Mean Cost|Episode violation rate|'
    (D/'episodes.md').write_text('\n'.join(['# E350 · All episodes','',rules,'','|Split|Policy|Seed|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|'+'---|'*11,*episodes])+'\n')
    (D/'contrasts.md').write_text('\n'.join(['# E350 · Paired differences in episode-3 mean and cumulative Return',dec,rules,'',header,'|'+'---|'*9,*pairs])+'\n')
    diag=['# E350 · Results conditional on rule branching · only rate is over all paths',dec,rules,'','|Split|Metric|Mean|95% interval|Seeds 52/53/54|DPT collection|ASTEROID collection|Mean Cost|Episode violation rate|','|'+'---|'*9]
    for sp,v in st.items():
        for k,t in v.items():
            if '/' in k:
                diag.append(f"|{sp}|{k} [mixed · includes heuristic]|{t['mean']:.8f}|[{t['lo']:.8f},{t['hi']:.8f}]|"+' / '.join(f'{x:.8f}' for x in t['seeds'])+f"|{t['DPT']:.8f}|{t['ASTEROID']:.8f}|—|—|")
    (D/'sensitivity.md').write_text('\n'.join(diag)+'\n')
    lines=['# E350 · Initial rule branching in Alchemy','',dec,'',rules,'',
        'The primary contrast is OOD branch-conditional FM Same−Z at 0.5 points. [Conditional results](E350/sensitivity.md) The tables after the primary contrast below are overall results including worlds that did not branch. The cumulative difference equals the episode-3 difference.',
        *[f"{sp} FM [mixed · includes heuristic] branched {v['count']}/18432 ({v['groups']} groups), Same−Z {v['mean']:+.6f} [{v['lo']:+.6f}, {v['hi']:+.6f}], Cost and violation rate undefined." for sp in SPLITS for v in [st[sp]['FM/conditional_Z']]],'',
        '[All episodes](E350/episodes.md) · [All paired differences](E350/contrasts.md) · [Statistics](E350/statistics.json)','',
        '|Split|Method|Episode-3 Return|Cumulative Return|Mean Cost|Episode violation rate|','|'+'---|'*6,*summary,'',header,'|'+'---|'*9,
        *[v for v in pairs if '|FM_Same-' in v or '|Gaussian_Same-Gaussian_Z ' in v]]
    for name in names:
        m,arm=name.split('_')
        for j,s in enumerate(SS):
            rows=[dict(episode=i+1) for i in range(3)]
            for sp in SPLITS:
                y=curves[sp,name][j]
                for i,row in enumerate(rows):
                    row[sp+'/episode']=i+1
                    row[sp+'/return']=float(y[i])
                    row[sp+'/cumulative_return']=float(y[:i+1].sum())
                for ref in names:
                    if ref!=name:rows[-1][sp+'/delta_'+ref]=st[sp][name+'-'+ref]['seeds'][j]
                if arm=='Same':
                    for k,t in st[sp].items():
                        if k.startswith(m+'/'):rows[-1][sp+'/'+k.split('/')[1]]=t['seeds'][j]
            md,rr=package('E350','Alchemy reveal','DPT_Same',name,s,rows,eval_seed=[ES,ES+1],K=3,H=20,retained_history=True,trials_per_split=B,rules=rules,intervention=arm,policy=m)
            md['job_type']='eval'
            md['config'].update(comparison_suite='alchemy_reveal',comparison_variable='matched_revelation',training_budget='E209 frozen')
            jobs.append((md,rr))
    assert len(jobs)==36
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E350',lines,dec,paths(),lambda:jobs)
    log(dec)

def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(d,s,m).exists() for d,s in keys for m in BASE):
            ssh('umask 077; mkdir -p '+R)
            for f in [GPU,CODE,P/'recovery_gpu.py',P/'reveal_rules.py']:upload(f)
        banks=[]
        for sp in SPLITS:
            with np.load(D/(sp+'.npz')) as z:banks.append(dict(z))
        def run(k):
            worker(k)
            return audit(k,banks[k[0]])
        with ThreadPoolExecutor(6) as pool:
            results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E350-*.npz'))==set(paths())
        publish(results)
    assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=360,check=True)
    except sub.SubprocessError:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E350','E350')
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
