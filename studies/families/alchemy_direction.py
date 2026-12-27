"""E295. Direction recovery and action value on fresh paired queries."""
import fcntl,itertools,os,sys,time,json,subprocess as sub,traceback
from pathlib import Path
import numpy as np
from fixed_trial import REPO,ROOT,P,out,modeldir,training,digest,read,raw,paused,write,SPLITS
D=out(295)
PLAN=REPO/'research/protocols/20261222_alchemy_direction.md'
SS=(52,53,54)
BASE=('DPT','ASTEROID','Replay','Point','Gaussian','GMM4','FM')
ES=2026370295
BS=2026470295
B=256
PAIR=np.arange(B)^1
import ctypes as ct,subprocess,tempfile
from alchemy_twins import probe
from shape_publish import report,package
JOBS=list(itertools.product(SS,SPLITS))
def dst(s,sp):return raw(295,s,'Direction',sp)
def log(msg):
    line=time.strftime('%F %T KST | E295 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def guard(full=False):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if paused(295):raise SystemExit(8)
    if full:
        cfg=read(D/'manifest.json')
        assert digest(PLAN)==digest(D/'registered.md')==cfg['protocol']
        assert cfg==json.loads(json.dumps(meta()))
def previous():
    return [out(177)/'train.npz']+[out(i)/(sp+'.npz') for i in (177,209,243,294) for sp in SPLITS]
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),training(209),*previous(),v/'types/stones_and_potions.py',v/'symbolic_alchemy.py']
    files+=[P/(k+'.py') for k in ('official_env','official_bank','prefix_run','prefix_model','parity_run','fixed_trial','shape_publish')]
    files+=[P/'alchemy_twins.py',P/'official_teacher.cpp',P/'choice_values.cpp',ROOT/'deps/teacher177.so']
    for s,m in itertools.product(SS,BASE):
        p=modeldir(209,s)/(m+'.msgpack')
        info=read(p.with_suffix('.json'))
        assert digest(p)==info['sha'] and info['protocol']==digest(training(209))
        files.extend([p,p.with_suffix('.json')])
    return dict(experiment_id='E295',comparison_suite='alchemy_direction',comparison_variable='reaction_path',
        baseline='FM',methods=BASE,seeds=SS,eval_seed=[ES,ES+1],bootstrap_seed=BS,protocol=digest(PLAN),
        world_starts=[2026170295,2026270295],attempt=1,K=10,H=20,retained_history=True,trials_per_split=B,
        training_budget='frozen E209, 0 updates',gpu='CPU only',expected=6,threshold=.6,draws=32,min_pairs=64,
        evaluation_protocol='paired opposite signs, shared 20 probe commands then trial 2 query offline',
        primary='OOD FM A minus 50%',tags=['icrl-comparison','alchemy_direction','E295'],
        trigger='6 arrays plus sign, DP and world checks',template='paired differences, local expected loss, raw hashes, W&B',
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def seen():
    a=set()
    for p in previous():
        with np.load(p) as z:a.update(map(tuple,z['world']))
    return a
def bank(sp):
    with np.load(D/(sp+'.npz')) as f:return dict(f)
def prepare():
    from official_bank import native,tables,al
    orig=al.graph_distr
    cs=al.possible_constraints()
    dist=orig(cs)
    al.possible_constraints=lambda:cs
    al.graph_distr=lambda x:dist if x is cs else orig(x)
    used=seen()
    for j,sp in enumerate(SPLITS):
        f=D/(sp+'.npz')
        if not f.exists():
            start=2026170295+100000*j
            level='rotation_and_'+('random_bottleneck' if j==0 else 'bottleneck3')
            rows=[]
            for seed in range(start,start+10000):
                guard()
                r=tables(native(level,seed))
                r['source']=np.int64(seed)
                z=r['world'].copy()
                z[:9]*=-1
                arr=r['moves'][:,np.arange(6)^1]
                z[21:]=(arr!=np.arange(8)[:,None]).flatten()
                if tuple(z) in used or tuple(r['world']) in used:continue
                used.update([tuple(z),tuple(r['world'])])
                rows.extend([r,dict(r,world=z,moves=arr)])
                if len(rows)%64==0:log(f'{sp} {len(rows)}/{B} worlds')
                if len(rows)==B:break
            assert len(rows)==B
            write(f,**{k:np.stack([w[k] for w in rows]) for k in rows[0]})
        else:used.update(map(tuple,bank(sp)['world']))
    audit_banks()
def audit_banks():
    used=seen()
    hashes={}
    for sp in SPLITS:
        w=bank(sp)
        hashes[sp]=digest(D/(sp+'.npz'))
        for k in ('obs','pots','stones','source','pay'):np.testing.assert_array_equal(w[k],w[k][PAIR])
        assert len(np.unique(w['source']))==128
        z=w['world']
        assert z.shape==(B,69) and len(set(map(tuple,z)))==B and used.isdisjoint(map(tuple,z))
        used.update(map(tuple,z))
        np.testing.assert_array_equal(z[:,:9],-z[PAIR,:9])
        np.testing.assert_array_equal(z[:,9:21],z[PAIR,9:21])
        np.testing.assert_array_equal(w['moves'],w['moves'][PAIR][:,:,np.arange(6)^1])
        np.testing.assert_array_equal(z[:,21:],(w['moves']!=np.arange(8)[None,:,None]).reshape(B,-1))
        probe(w)
    if (D/'banks.json').exists():assert hashes==read(D/'banks.json')
    else:write(D/'banks.json',**hashes)
def build():
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        lib=tmp+'/values.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(P/'choice_values.cpp'),'-o',lib],check=True)
        fn=ct.CDLL(lib).values
        fn.argtypes=[ct.c_int]+[ct.c_void_p]*5
        fn.restype=None
        return fn
def values(fn,a):
    arr=[np.ascontiguousarray(v,np.int32) for v in [a['moves'],a['pay'],a['pots'][:,0],a['states']]]
    assert [v.shape for v in arr]==[(B,8,6),(B,8),(B,12),(B,20,15)]
    assert (arr[0]>=0).all() and (arr[0]<8).all() and (arr[2]>=0).all() and (arr[2]<6).all()
    assert np.isin(arr[-1][:,:,:3],np.arange(9)).all()
    q=np.full((B,20,40),-100,np.int32)
    fn(B,*[v.ctypes.data for v in arr],q.ctypes.data)
    return q

def menu(w,fn):
    from official_env import labels,query,start,mask
    import jax.numpy as j
    state=np.zeros((B,20,15),np.int32)
    state[:,:,:3]=8
    state[:,0,:3]=w['stones'][:,1]
    state[:,0,3:]=1
    second=dict(w,pots=w['pots'][:,1:2],states=state)
    q=values(fn,second)[:,0]
    ac,v=labels(second,state[:,None])
    np.testing.assert_array_equal(q.max(1),v[:,0,0])
    np.testing.assert_array_equal(q[np.arange(B),ac[:,0,0]],q.max(1))
    assert q.min()>=-9 and q.max()<=45
    dev={k:j.asarray(w[k]) for k in ('stones','pots','obs')}
    x=np.asarray(query(dev,start(dev,1),1,0))
    assert mask(x).all() and np.array_equal(x,x[PAIR])
    return x,q

def public(tok,w,q):
    row=np.arange(B)
    reveal=np.zeros((B,3),int)
    for t in range(12):
        c=np.rint((tok[:,t,15+2*t]+1)*3).astype(int)
        np.testing.assert_array_equal(c,w['pots'][:,0,t])
        i=5*(t%3)+3
        d=np.sign(tok[:,t+1,i]-tok[:,t,i])*(2*(c%2)-1)
        prev=reveal[row,c//2]
        assert ((prev==0)|(d==0)|(d==prev)).all()
        reveal[row,c//2]=np.where(d,d,prev)
    truth=w['world'][:,:9].reshape(B,3,3).sum(-1)
    assert (np.abs(truth)==1).all() and ((reveal==0)|(reveal==truth)).all()
    both=(reveal*reveal[PAIR]<0)
    val=np.full(B,np.nan)
    for i in row:
        dif=[]
        for a in np.where(both[i])[0]:
            up=2*a+int(reveal[i,a]>0)
            plus,minus=[np.flatnonzero(w['pots'][i,1]==u) for u in (up,up^1)]
            if len(plus) and len(minus):
                for h in range(3):
                    k=2+13*h
                    dif.append(q[i,k+plus[0]]-q[i,k+minus[0]])
        if dif:val[i]=np.mean(dif)
    return reveal,both,val

def runner(kind):
    import jax,jax.numpy as j
    from prefix_model import Policy,Estimator,encode
    from parity_run import Mixture
    est=Mixture(69) if kind=='GMM4' else Estimator(kind,69) if kind in BASE[3:] else None
    @jax.jit
    def run(p,tok,x,world,seed):
        mem=encode(p['polmem'],tok)
        valid=j.ones((B,20),bool)
        mate=j.arange(B)^1
        def prob(h,z):
            return jax.nn.softmax(Policy(40,False).apply(p['policy'],h,valid,x,z))
        if est is None:
            z=j.zeros((B,0,1))
            return dict(normal=prob(mem,z)[None],read=prob(mem[mate],z)[None])
        def draw(key):
            args={} if kind=='GMM4' else dict(noise=jax.random.normal(key,(B//2,1,69)))
            sides=[est.apply(p['est'],mem[i::2],valid[i::2],key,**args) for i in (0,1)]
            z=j.stack(sides,axis=1).reshape(B,1,69)
            return dict(z=z[:,0],normal=prob(mem,z),read=prob(mem[mate],z),swap=prob(mem,z[mate]))
        ans=jax.lax.map(draw,jax.random.split(jax.random.PRNGKey(seed),1 if kind=='Point' else 32))
        ans.update(truth=prob(mem,world[:,None])[None],mate=prob(mem,world[mate,None])[None])
        return ans
    return run

def inspect_cell(r,w,s,sp,x,q,tok):
    assert r['protocol']==digest(PLAN) and r['seed']==s and r['split']==sp
    for k,a in dict(query=x,q=q,token=tok,world=w['world']).items():np.testing.assert_array_equal(r[k],a)
    reveal,both,v=public(tok,w,q)
    def pair(a):return a.reshape(-1,2).mean(1)
    def accuracy(sign):
        hit=(1+sign*reveal)*.5
        return pair((hit*both).sum(-1)/np.maximum(1,both.sum(-1)))[both[::2].any(1)]
    assert (accuracy(np.ones_like(reveal))==.5).all()
    out={'V':pair(v)[np.isfinite(pair(v))]}
    for m in BASE:
        draws=32 if m in BASE[4:] else 1
        def prob(name):
            y=r[m+'_'+name].astype(float)
            assert y.shape==(1 if name in ('truth','mate') else draws,B,40) and (y>=0).all()
            np.testing.assert_allclose(y.sum(-1),1,atol=1e-6)
            return y/y.sum(-1,keepdims=True)
        def value(p):return (p.mean(0)*q).sum(-1)
        a,b=prob('normal'),prob('read')
        out[m+'/L']=pair(q.max(-1)-value(a))
        out[m+'/Gr']=pair(value(a)-value(b))
        out[m+'/TVr']=pair(abs(a-b).sum(-1).mean(0)*.5)
        if m in BASE[3:]:
            z=r[m+'_z'].astype(float)
            assert z.shape==(draws,B,69) and np.isfinite(z).all()
            d=z[:,:,:9].reshape(draws,B,3,3).sum(-1)
            out[m+'/A']=accuracy(np.sign(d).mean(0))
            out[m+'/M']=accuracy(np.sign(d.mean(0)))
            c=prob('swap')
            out[m+'/Gz']=pair(value(a)-value(c))
            out[m+'/TVz']=pair(abs(a-c).sum(-1).mean(0)*.5)
            out[m+'/T']=pair(value(prob('truth'))-value(prob('mate')))
    for m,b in itertools.product(BASE,(*BASE[:3],'FM')):
        if m!=b:out[m+'/L-'+b]=out[m+'/L']-out[b+'/L']
    out['FM/A-0.5']=out['FM/A']-.5
    return out

def summarize(cells):
    idx={}
    def stats(arr):
        a=np.stack(arr)
        n=a.shape[1]
        if n==0:return dict(n=0)
        if n not in idx:idx[n]=np.random.default_rng(BS).integers(n,size=(10000,n))
        lo,hi=np.percentile(a.mean(0)[idx[n]].mean(1),[2.5,97.5])
        return dict(n=n,mean=a.mean(),lo=lo,hi=hi,seeds=a.mean(1).tolist())
    return {sp:{k:stats([cells[s,sp][k] for s in SS]) for k in cells[SS[0],sp]} for sp in SPLITS}

def verdict(t):
    a=t['OOD']['FM/A']
    if min(t[sp][m]['n'] for sp in SPLITS for m in ('FM/A','V'))<64:return 'on hold · too few observable pairs'
    if t['OOD']['V']['lo']<=0:return 'on hold · direction value uncertain'
    if a['hi']<.60:return 'below threshold · upper bound on the direction recovery rate of FM samples is under 60%'
    if a['lo']>.60 and min(a['seeds'])>.5 and t['ID']['FM/A']['mean']>.5:
        if t['OOD']['FM/Gz']['lo']>0:return 'direction recovery candidate · review replication of action use'
        return 'direction recovery candidate · action use on hold'
    return 'on hold · FM direction recovery threshold uncertain'

def publish(cells):
    t=summarize(cells)
    write(D/'statistics.json',**t)
    dec=verdict(t)
    rules=PLAN.read_text().split('All arms ')[1].split('## Verdict')[0].strip()
    lines=['# E295 · Public direction and action value in Alchemy · offline diagnostic','',dec,'',
           'E209 frozen models 52·53·54. 128 pairs each for ID·OOD, 256 worlds. Generation start 2026170295·2026270295, draws 2026370295·2026370296. First query of the second episode keeping the first 20 transitions of K10 H20. No policy rollouts.',
           '', 'All arms '+rules,'','Rates are 0~1; Q* is in units of that episode score. 95% intervals from 10,000 pair resamples after averaging models. [Per-seed paired differences and full table](E295/cells.md)','','|Split|Method/metric|Pairs|Mean|95% interval|52 / 53 / 54|','|---|---|---:|---:|---|---|']
    long=['# E295 · Per-condition diagnostics and paired differences of L','',lines[5], '',*lines[-2:]]
    for sp in SPLITS:
        for k,v in t[sp].items():
            if not v['n']:continue
            line=f"|{sp}|{k}|{v['n']}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in v['seeds'])+'|'
            long.append(line)
            if '/L-' not in k:lines.append(line)
    (D/'cells.md').write_text('\n'.join(long)+'\n')
    jobs=[]
    for m in BASE:
        for i,s in enumerate(SS):
            row={sp+'/'+k.split('/')[-1]:v['seeds'][i] for sp in SPLITS for k,v in t[sp].items()
                 if v['n'] and (k.startswith(m+'/') or k=='V')}
            md,rows=package('E295','Alchemy direction','FM',m,s,[row],eval_seed=[ES,ES+1],K=10,H=20,
                history='retained first 20 tokens',trials_per_split=B,rules=rules)
            md['config'].update(comparison_suite='alchemy_direction',comparison_variable='reaction_path')
            jobs.append((md,rows))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E295',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)

def pipeline():
    guard(True)
    prepare()
    import jax
    from prefix_run import load_model
    assert jax.default_backend()=='cpu'
    runs={m:runner(m) for m in BASE}
    cells={}
    fn=build()
    for j,sp in enumerate(SPLITS):
        w=bank(sp)
        tok=probe(w)
        x,q=menu(w,fn)
        public(tok,w,q)
        for s in SS:
            guard()
            target=dst(s,sp)
            if not target.exists():
                r=dict(query=x,q=q,token=tok,world=w['world'],seed=s,split=sp,protocol=digest(PLAN))
                for m in BASE:
                    guard()
                    par=load_model(modeldir(209,s)/(m+'.msgpack'),training(209))
                    for name,y in runs[m](par,tok,x,w['world'],ES+j).items():r[m+'_'+name]=np.asarray(y)
                inspect_cell(r,w,s,sp,x,q,tok)
                write(target,**r)
            with np.load(target) as f:cells[s,sp]=inspect_cell(f,w,s,sp,x,q,tok)
            log(f'{s} {sp} public reaction and action value verification complete')
    guard(True)
    assert set((ROOT/'raw').glob('E295-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(cells)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E295','E295')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E295-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
