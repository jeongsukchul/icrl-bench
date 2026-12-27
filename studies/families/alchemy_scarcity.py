"""E346. Observed graph planning with a first-dose refund control."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from scarcity_public import solve,plan
from shape_publish import report,package
from alchemy_bound import codes
from alchemy_twins import SS,modeldir,training
from public_options import HOST,SSH,sync,ssh
from recovery_gpu import BASE,ARMS,N,G,B,arms,sources,flat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess as sub,traceback,tempfile,ctypes as ct
D=out(346)
GPU=P/'scarcity_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_alchemy_346'
PLAN=REPO/'research/protocols/20261222_alchemy_scarcity.md'
SEEDS=(2039110000,2039120000)
ES,BS=2039140000,2039150000
keys=list(itertools.product((1,0),SS))

eq=np.testing.assert_array_equal
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E346-{SPLITS[d]}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def cell(d):return raw(346,0,'Q',SPLITS[d])
def public(d,s):return raw(346,s,"Public",SPLITS[d])
def paths():return [public(d,s) for d,s in keys]+ [dst(d,s,m) for d,s in keys for m in BASE]+[cell(d) for d in range(2)]
def model(s,m):return modeldir(209,s)/(m+'.msgpack')
def log(msg):
    line=time.strftime('%F %T KST | E346 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f: print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    fs=[Path(__file__),PLAN,GPU,CODE,training(209),P/'shape_publish.py',P/'public_options.py',P/'alchemy_bound.py',
        P/'alchemy_recovery.py',P/'scarcity.cpp',P/'scarcity_public.py',P/'selection_gpu.py',P/'official_teacher.cpp',P/'recovery_gpu.py',ROOT/'deps/teacher177.so',P/'official_bank.py',P/'official_env.py',P/'parity_run.py',
        P/'alchemy_twins.py',P/'fixed_trial.py',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    for d,s in keys:
        fs.extend([inp(d,s),D/(SPLITS[d]+'.npz')])
        for m in BASE:
            f=model(s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(training(209))
            fs.extend([f,f.with_suffix('.json')])
    return dict(experiment_id='E346',baseline='DPT',comparison_suite='alchemy_scarcity',
        comparison_variable='public_inventory_cost',methods=BASE,arms=['U','A','F','I','W','Z','O'],seeds=SS,
        eval_seed=[ES,ES+1],world_starts=SEEDS,permutation_seed=2039130000,bootstrap_seed=BS,
        K=10,H=20,groups=G,trials_per_split=B,retained_history=True,attempt=1,protocol=digest(PLAN),
        training_budget='E209 frozen 0 updates',tags=['E346','alchemy-scarcity','icrl-comparison'],
        primary='OOD C and J, then FM A-F A-I A-W A-U, then A-Z',
        threshold=.05,expected=len(paths()),trigger='42 paired noise tables, two Q tables and six public plans',
        evaluation_protocol='48 mappings, two donors, 16 draws, trial 10 first query after 180 transitions',
        template='paired intervals, donor means, local runs and diagnostic controls',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(346):raise SystemExit(8)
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
            order=np.random.default_rng(2039130000+1000*d+i).permutation(N)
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
    with (ROOT/'logs'/f'E346-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu scarcity_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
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
    log(f'{SPLITS[d]} s{s} 7 methods complete')
def build(folder=D):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        lib=tmp+'/values.so'
        sub.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(P/'scarcity.cpp'),'-o',lib],check=True)
        fn=ct.CDLL(lib).scarcity
        fn.argtypes=[ct.c_int]+[ct.c_void_p]*5
        fn.restype=None
        return fn

def table(d,w,fn):
    from official_env import labels
    guard()
    path=cell(d)
    moves=w['moves'].reshape(B,8,6);pay=w['pay'].repeat(N,0)
    pots=w['end_pots'].reshape(G,1,12).repeat(N,0)
    st=np.zeros((B,20,15),np.int32);st[:,:,:3]=8
    st[:,0,:3]=w['end_stones'].reshape(G,3).repeat(N,0);st[:,0,3:]=1
    if not path.exists():
        q,_,cost=solve(fn,moves,pay,pots[:,0],st[:,0,:3])
        write(path,q=q,cost=cost,bank=digest(D/(SPLITS[d]+'.npz')),protocol=digest(PLAN))
    with np.load(path) as f:
        assert f['bank']==digest(D/(SPLITS[d]+'.npz')) and f['protocol']==digest(PLAN)
        q=f['q']
        cost=f['cost']
    eq(q[:,0],labels(dict(moves=moves,pay=pay,pots=pots),st[:,:1,None])[1][:,0,0])
    return q.astype(float),cost.astype(float)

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
    path=public(d,s)
    rows=[]
    for tok,a,r in zip(z['tokens'],z['action'],z['reward']):
        replay(pre,a.reshape(B,9,20),r.reshape(B,9,20))
        eq(tok[:,:,41:81].argmax(-1),a)
        np.testing.assert_allclose(tok[:,:,-1],r/15,atol=1e-6)
        if not path.exists():rows.append(plan(fn,tok,q))
    src=digest(dst(d,s,'DPT'))
    if rows:
        write(path,source=src,protocol=digest(PLAN),**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    with np.load(path) as f:
        assert f['source']==src and f['protocol']==digest(PLAN)
        eq(f['inventory'][:,::2],f['inventory'][:,1::2])
        eq(f['inventory'][0],f['inventory'][1])
        return {k:f[k].astype(float) for k in ['inventory','actual','free','cost']}

def choose(p,score):
    rank=(p*(score-score[:,:,:1])[:,:,None]).sum(-1)
    good=rank==rank.max(-1,keepdims=True)
    return (p*good[...,None]).sum(-2)/good.sum(-1,keepdims=True)

def diagnostic(z,D,base,m):
    def prob(k):
        x=z[k].astype(float)
        assert x.shape==(2,B,16 if m in BASE[3:] else 1,40)
        assert np.isfinite(x).all() and x.min()>=0
        np.testing.assert_allclose(x.sum(-1),1,atol=1e-6)
        return x
    p=prob('pi')
    other=prob('swap') if m in BASE[3:] else p
    if m in BASE[3:]:
        assert z['z'].shape==(2,B,16,69) and np.isfinite(z['z']).all()
    if m=='Point':
        eq(p,np.broadcast_to(p[:,:,:1,:],p.shape))
    q,cost=D
    pair=np.arange(B)^1
    def val(pi):return (pi*q).sum(-1).reshape(2,G,N)
    u=val(p.mean(2))
    a=val(choose(p,base['actual']))
    free=val(choose(p,base['free']))
    inv=val(choose(p,base['inventory']))
    wrong=val(choose(p,base['actual'][:,pair]))
    zp=val(choose(other,base['actual']))
    o=(p*q[:,None]).sum(-1).max(-1).reshape(2,G,N)
    assert (o+1e-8>=np.maximum.reduce([a,u,free,inv,wrong])).all()
    if m in BASE[:4]:
        for x in (a,wrong,free,inv,o):np.testing.assert_allclose(x,u,atol=1e-8,rtol=0)
    def err(pred):return np.abs(pred-cost).mean(-1).reshape(2,G,N)
    own=err(base['cost'])
    mis=err(base['cost'][:,pair])
    zero=err(np.zeros_like(base['cost']))
    return {'C':mis-own,'J':zero-own,'MAE':own,'U':u,'A':a,'F':free,'I':inv,'W':wrong,
            'Z':zp,'O':o,'A-U':a-u,'A-F':a-free,'A-I':a-inv,'A-W':a-wrong,'A-Z':a-zp,'O-U':o-u}

def decision(st):
    stages=[('consumption-cost prediction',['C','J']),('FM sample selection',['A-F','A-I','A-W','A-U']),('contribution of estimated history',['A-Z'])]
    results=[]
    for name,keys_ in stages:
        rows=[st['OOD']['FM/'+k] for k in keys_]
        if any(r['hi']<.05 for r in rows):status='below threshold'
        elif all(r['mean']>=.05 and min(r['lo'],*r['seeds'],st['ID']['FM/'+k]['mean'])>0 for k,r in zip(keys_,rows)):status='supported'
        else:status='on hold'
        results.append(name+' '+status)
        if status!='supported':break
    if len(results)<3:results.append('follow-up test not entered')
    return ' · '.join(results)

def audit(k,w,D,fn):
    guard(True)
    d,s=k
    result={}
    for m in BASE:
        with np.load(dst(d,s,m)) as f:z=dict(f)
        assert z['signature']==digest(inp(d,s)) and z['method']==m and z['seed']==s and z['split']==SPLITS[d]
        assert z['eval_seed']==ES+d and z['protocol']==digest(PLAN) and z['bank']==digest(out(346)/(SPLITS[d]+'.npz'))
        assert str(z['target']) in ('a6000','v100') and int(z['device']) in ((3,1,2) if z['target']=='a6000' else (0,2,4,7,1,5,6))
        eq(w['world'],z['world'])
        if m=='DPT':
            ref=z;base=public_scores(w,z,d,s,fn)
        else:
            for name in ('action','reward','uuid'):eq(z[name],ref[name])
        result[m]=diagnostic(z,D,base,m)
    log(f'{SPLITS[d]} s{s} observations, samples, probabilities and values verified')
    return result

def publish(raws):
    ix=np.random.default_rng(BS).integers(G,size=(10000,G))
    def stat(x):
        y=x.mean((0,1,3))
        lo,hi=np.percentile(y[ix].mean(1),[2.5,97.5])
        return dict(mean=float(y.mean()),lo=float(lo),hi=float(hi),seeds=x.mean((1,2,3)).tolist(),
            DPT=float(x[:,0].mean()),ASTEROID=float(x[:,1].mean()))
    st={};brief=[];pairs=[];jobs=[]
    for d,sp in enumerate(SPLITS):
        q=st[sp]={}
        vals={m:{k:np.stack([raws[d,s][m][k] for s in SS]) for k in raws[d,SS[0]][m]} for m in BASE}
        for m in BASE:
            for k,x in vals[m].items():
                q[m+'/'+k]=stat(x)
                if k not in ('U','A'):continue
                for ref in ('DPT','ASTEROID','FM','Gaussian','GMM4'):
                    if ref!=m and k in vals[ref]:q[m+'-'+ref+'/'+k]=stat(x-vals[ref][k])
            def fmt(k):
                a=q.get(m+'/'+k)
                return f"{a['mean']:+.6f} [{a['lo']:+.6f}, {a['hi']:+.6f}]" if a else 'not applicable'
            brief.append('|'+sp+'|'+m+' [mixed · includes heuristic]|'+'|'.join(map(fmt,['C','J','MAE','U','A','A-F','A-I','A-W','A-U','A-Z','O-U']))+'|')
        for name,v in q.items():
            pairs.append(f"|{sp}|{name}|{v['mean']:.7f}|[{v['lo']:.7f}, {v['hi']:.7f}]|"+' / '.join(f'{x:.7f}' for x in v['seeds'])+f"|{v['DPT']:.7f}|{v['ASTEROID']:.7f}|")
    dec=decision(st)
    write(D/'statistics.json',**st)
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    text='Offline diagnostic. C is the reduction in mean absolute error (MAE) of consumption cost versus the pair, J versus inventory alone. The three numbers are common to all methods. U uniform, A observation plan, F first consumption waived, I inventory alone, W pair reaction table, Z pair estimate, [ground-truth reference] O best. Actual Q expectations and paired 95% intervals per group.'
    (D/'contrasts.md').write_text('\n'.join(['# E346 · Paired statistics and per-collector means',dec,rules,text,'','|Split|Contrast|Mean|Interval|52 / 53 / 54|DPT collection|ASTEROID collection|','|---|---|---|---|---|---|---|',*pairs])+'\n')
    lines=['# E346 · Inventory consumption cost and sample selection in Alchemy','',dec,'',rules,'',text,
        'After C·J pass, FM A−F·A−I·A−W·A−U, and finally A−Z. Threshold 0.05 each. [Seeds and paired differences](E346/contrasts.md) · [Statistics](E346/statistics.json)','',
        '|Split|Method|C|J|MAE|U|A|A−F|A−I|A−W|A−U|A−Z|O−U|','|'+'---|'*13,*brief]
    for m in BASE:
        for i,s in enumerate(SS):
            row={sp+'/'+k:v['seeds'][i] for sp in SPLITS for name,v in st[sp].items() for method,k in [name.split('/')] if method==m}
            row['diagnostic_step']=1
            md,rr=package('E346','Alchemy scarcity','DPT',m,s,[row],eval_seed=[ES,ES+1],K=10,H=20,
                retained_history=True,trials_per_split=B,rules=rules,intervention='inventory cost',policy=m)
            md['config'].update(comparison_suite='alchemy_scarcity',comparison_variable='public_inventory_cost',training_budget='E209 frozen')
            jobs.append((md,rr))
    assert len(jobs)==21
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E346',lines,dec,paths(),lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(d,s,m).exists() for d,s in keys for m in BASE):
            ssh('umask 077; mkdir -p '+R)
            for f in [GPU,CODE,P/'recovery_gpu.py',P/'selection_gpu.py']:upload(f)
        banks=[]
        for sp in SPLITS:
            with np.load(D/(sp+'.npz')) as z:banks.append(dict(z))
        fn=build()
        def run(k):
            worker(k)
            return audit(k,banks[k[0]],tables[k[0]].result(),fn)
        with ThreadPoolExecutor(2) as cpu, ThreadPoolExecutor(6) as pool:
            tables=[cpu.submit(table,d,w,fn) for d,w in enumerate(banks)]
            results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E346-*.npz'))==set(paths())
        publish(results)
    assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=360,check=True)
    except sub.SubprocessError:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E346','E346')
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
