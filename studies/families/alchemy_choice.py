"""E291. Frozen first-trial diagnostic on paired E243 tapes."""
from pathlib import Path
import os,sys,fcntl,ctypes as ct,subprocess,tempfile,traceback
from fixed_trial import REPO,ROOT,P,training,read,digest,write,raw,out,path,paused,modeldir,SPLITS
from shape_publish import package,report
import numpy as np
import itertools,time,json
D=out(291)
PLAN=REPO/'research/protocols/20261222_alchemy_choice.md'
SS=(52,53,54)
DON=('ASTEROID','DPT')
NAMES=(*DON,'FMMean','Best8','Near8','Truth','Wrong')
JOBS=list(itertools.product(SS,SPLITS,DON))
ES,NOISE,BOOT=2026130243,2026152291,2026153291
def dst(s,sp,m):return raw(291,s,m,sp)
def log(msg):
    msg=time.strftime('%F %T KST | E291 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(msg,file=f)
    print(msg,flush=True)

def meta():
    c=read(out(243)/'manifest.json')
    assert c['seeds']==list(SS) and c['eval_seed']==ES and c['K']==10 and c['H']==20
    checks=read(out(243)/'check.json')['sha256']
    files=[PLAN,Path(__file__),out(243)/'check.json',out(243)/'manifest.json',training(209),
           ROOT/'deps/teacher177.so',P/'official_teacher.cpp',P/'choice_values.cpp']
    files+=[P/(k+'.py') for k in ['prefix_model','prefix_run','official_env','shape_publish','fixed_trial','cross_success','parity_run']]
    for sp in SPLITS:
        f=out(243)/(sp+'.npz')
        assert c['files'][str(f.relative_to(REPO))]==digest(f)
        files.append(f)
    for s,m in itertools.product(SS,(*DON,'FM')):
        f=modeldir(209,s)/(m+'.msgpack')
        assert digest(f)==read(f.with_suffix('.json'))['sha']==c['files'][str(f.relative_to(REPO))]
        files.extend([f,f.with_suffix('.json')])
    for s,sp,m in JOBS:
        f=path(243,m,s,s,sp)
        assert checks[f.name]==digest(f)
        files.append(f)
    return dict(experiment_id='E291',comparison_suite='alchemy_choice',comparison_variable='code_selection',
        methods=NAMES,donors=DON,seeds=SS,eval_seed=ES,noise_seed=NOISE,bootstrap_seed=BOOT,attempt=1,
        K=10,H=20,retained_history=True,trials_per_split=128,baseline='FMMean',training_budget='frozen 0 updates',
        tags=['E291','alchemy_choice','icrl-comparison'],evaluation_protocol='E243 first trial all 20 queries only',
        primary='OOD ASTEROID FMMean minus Best8 local loss sum',threshold=.5,expected=12,
        trigger='12 verified arrays',template='local loss and paired gaps per donor split seed, links',
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(291):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(PLAN)==digest(D/'registered.md')

def tape(s,sp,m):
    from cross_success import stamp
    from official_env import query,step,start
    import jax.numpy as j
    with np.load(out(243)/(sp+'.npz')) as a:w={k:j.asarray(v) for k,v in a.items() if k!='source'}
    with np.load(path(243,m,s,s,sp)) as a:
        assert a['method']==m and a['seed']==a['recipient']==s and a['eval_seed']==ES and a['split']==sp
        np.testing.assert_array_equal(a['world'],w['world'])
        act=a['actions'];total=a['reward'][:,0];ref=a['stamp']
    states=[];tokens=[];rewards=[]
    x=start(w,0)
    for t in range(20):
        states.append(np.asarray(x))
        q=np.asarray(query(w,x,0,t))
        x,r=step(w,x,0,j.asarray(act[:,t]))
        rewards.append(np.asarray(r))
        tokens.append(np.c_[q,np.eye(40,dtype='f')[act[:,t]],np.full(128,t==19,dtype='f'),np.asarray(r)/np.float32(15)].astype('f'))
    tok=np.stack(tokens,1);rewards=np.stack(rewards,1)
    np.testing.assert_array_equal(rewards.sum(1),total)
    # Match the reciprocal multiplications in the archived GPU tape bit for bit.
    baseline=tok.copy()
    tok[:,:,15:39:2]=np.where(tok[:,:,16:39:2],1,np.asarray(w['pots'])[:,0,None,:].astype('f')*np.float32(1/3)-1)
    tok[:,:,40]=np.arange(20,dtype='f')*np.float32(1/20)
    tok[:,:,-1]=rewards.astype('f')*np.float32(1/15)
    np.testing.assert_allclose(tok,baseline,atol=2e-7)
    np.testing.assert_array_equal(stamp(tok),ref)
    return dict(world=np.asarray(w['world']),states=np.stack(states,1),tokens=tok,actions=act,rewards=rewards,
                **{k:np.asarray(w[k]) for k in ('moves','pay','pots')})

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
    assert [v.shape for v in arr]==[(128,8,6),(128,8),(128,12),(128,20,15)]
    assert (arr[0]>=0).all() and (arr[0]<8).all() and (arr[2]>=0).all() and (arr[2]<6).all()
    assert np.isin(arr[-1][:,:,:3],np.arange(9)).all()
    q=np.full((128,20,40),-100,np.int32)
    fn(128,*[v.ctypes.data for v in arr],q.ctypes.data)
    return q

def backend():
    import jax,jax.numpy as j
    from prefix_model import Policy,Estimator,encode
    from official_env import mask
    from prefix_run import load_model
    assert jax.default_backend()=='cpu'
    @jax.jit
    def infer(par,tok,t,world,k):
        valid=j.broadcast_to(j.arange(20)<t,(128,20))
        q=tok[:,t,:41]
        past=j.where(valid[:,:,None],tok,0)
        mem=[encode(p['polmem'],past) for p in par]
        def prob(i,z):
            logits=Policy(40,False).apply(par[i]['policy'],mem[i],valid,q,z)
            return jax.nn.softmax(j.where(mask(q),logits,-1.e9))
        def sample(key):
            return Estimator('FM',69).apply(par[2]['est'],mem[2],valid,key,noise=jax.random.normal(key,(128,1,69)))[:,0]
        z=jax.vmap(sample)(jax.random.split(k,8))
        choices=j.concatenate([z,world[None],j.roll(world,-1,axis=0)[None]])
        f=jax.vmap(lambda h:prob(2,h[:,None]))(choices)
        return z,j.concatenate([j.stack([prob(i,j.zeros((128,0,1))) for i in range(2)]),f])
    def run(s,sp,a):
        par=[load_model(modeldir(209,s)/(m+'.msgpack'),training(209)) for m in (*DON,'FM')]
        def one(t):
            k=jax.random.fold_in(jax.random.PRNGKey(NOISE),20*SPLITS.index(sp)+t)
            return infer(par,a['tokens'],t,a['world'],k)
        z,pi=zip(*(one(t) for t in range(20)))
        return np.stack(z,2),np.stack(pi,2)
    return run

def inspect_cell(r,a,s,sp,m):
    from official_env import labels,mask
    import jax.numpy as j
    assert (r['seed'],r['split'],r['donor'],r['protocol'])==(s,sp,m,digest(PLAN))
    for k in ('tokens','world','actions','rewards','states'):np.testing.assert_array_equal(r[k],a[k])
    z,pi,q=r['codes'],r['prob'].astype(float),r['q']
    assert z.shape==(8,128,20,69) and pi.shape==(12,128,20,40) and q.shape==(128,20,40)
    assert np.isfinite(z).all() and np.isfinite(pi).all() and (pi>=0).all()
    legal=np.asarray(mask(j.asarray(a['tokens'][:,:,:41].reshape(-1,41)))).reshape(q.shape)
    np.testing.assert_array_equal(legal,q!=-100)
    assert (pi[:,~legal]==0).all() and np.max(abs(pi.sum(-1)-1))<1.e-6
    assert (q[legal]>=-3).all() and (q<=45).all()
    teacher,v=labels(a,a['states'][:,None])
    np.testing.assert_array_equal(q.max(-1),v[:,0])
    def take(b):return np.take_along_axis(q,b[:,:,None],axis=-1)[:,:,0]
    np.testing.assert_array_equal(take(teacher[:,0]),v[:,0])
    np.testing.assert_array_equal(take(a['actions']),a['rewards']+np.pad(v[:,0,1:],((0,0),(0,1))))
    np.testing.assert_array_equal((v[:,0]-take(a['actions'])).sum(1),v[:,0,0]-a['rewards'].sum(1))
    pi=pi/pi.sum(-1,keepdims=True)
    loss=(pi*(v[:,0,:,None]-q)).sum(-1)
    cand=loss[2:10]
    near=np.square(z.astype(float)-a['world'][None,:,None,:]).mean(-1).argmin(0)
    best=cand.argmin(0)
    ix=np.indices((128,20))
    rows=[loss[0],loss[1],cand.mean(0),cand.min(0),cand[near,ix[0],ix[1]],loss[-2],loss[-1]]
    tv=.5*abs(pi[2:10][best,ix[0],ix[1]]-pi[2:10].mean(0)).sum(-1)
    return dict(zip(NAMES,[v.sum(1) for v in rows]),TV=tv.mean(1))

def summarize(cells):
    ix=np.random.default_rng(BOOT).integers(128,size=(10000,128))
    by={k:np.stack([r[k] for r in cells]) for k in (*NAMES,'TV')}
    def summary(a):
        lo,hi=np.quantile(a.mean(0)[ix].mean(1),[.025,.975])
        return dict(mean=float(a.mean()),lo=float(lo),hi=float(hi),seeds=a.mean(1).tolist())
    stats={k:summary(v) for k,v in by.items()}
    for k,l,r in [('G','FMMean','Best8'),('N','FMMean','Near8'),('T','Wrong','Truth')]:
        stats[k]=summary(by[l]-by[r])
    for d in DON:
        for m in NAMES:
            if d!=m:stats[d+'-'+m]=summary(by[d]-by[m])
    return stats
def verdict(stats):
    g=stats['OOD_ASTEROID']['G']
    if g['hi']<.5:return 'stop scaling up first-episode candidate selection'
    if g['mean']>=.5 and g['lo']>0 and min(g['seeds'])>=.25 and min(stats[j]['G']['mean'] for j in ('ID_ASTEROID','OOD_DPT'))>=.25:
        return 'first-episode candidate value: candidate'
    return 'first-episode candidate value: on hold'

def label(m):
    return m+' [mixed · includes heuristic]'+(' [ground-truth reference]' if m in ('Best8','Near8','Truth','Wrong') else '')
def publish(cells):
    stats={sp+'_'+d:summarize([cells[s,sp,d] for s in SS]) for sp,d in itertools.product(SPLITS,DON)}
    dec=verdict(stats)
    write(D/'statistics.json',verdict=dec,stats=stats)
    rules=PLAN.read_text().split('## Frozen data and rules')[1].split('## Verdict and verification')[0]
    lines=['# E291 · Action value per first-episode candidate in official Symbolic Alchemy','',dec,'',
           'Offline diagnostic. No new rollout performance was measured. Independent Fable review [unverified].',rules,
           'L is the sum of local losses over 20 fixed queries; lower is better. G is FMMean−Best8, N is FMMean−Near8, T is Wrong−Truth. TV is the total variation distance between Best8 and the mean action distribution. Primary contrast: OOD ASTEROID G, practical threshold 0.5. Paired 95% intervals from 10,000 resamples of 128 worlds over three fixed seeds.',
           '', '[All paired differences](E291/cells.md) · [Verification](E291/check.json) · split/collector/local_loss.',
           '', '|Split and history|Method or contrast|Mean|95% interval|52 / 53 / 54|','|---|---|---|---|---|']
    long=lines[:7]+lines[-3:]
    for k,vals in stats.items():
        for m,v in vals.items():
            title=' − '.join(label(x) for x in m.split('-')) if m not in ('G','N','T','TV') else m
            line=f"|{k}|{title}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in v['seeds'])+'|'
            long.append(line)
            if '-' not in m:lines.append(line)
    (D/'cells.md').write_text('\n'.join(long)+'\n')
    jobs=[]
    for m in NAMES:
        for j,s in enumerate(SS):
            r={}
            for k,vals in stats.items():
                prefix=k.replace('_','/')+'/'
                r[prefix+'local_loss']=vals[m]['seeds'][j]
                if m=='FMMean':
                    for x in ('G','N','T','TV'):r[prefix+x]=vals[x]['seeds'][j]
            md,rows=package('E291','Alchemy choice','FMMean',m,s,[r],eval_seed=ES,K=10,H=20,
                            history='trial 1 only, pre-action prefix',trials_per_split=128,intervention=label(m),rules=rules)
            md['config'].update(comparison_suite='alchemy_choice',comparison_variable='code_selection')
            jobs.append((md,rows))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E291',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    cells={};fn=run=None
    for arg in JOBS:
        guard()
        s,sp,d=arg
        f=dst(*arg);a=tape(*arg)
        if not f.exists():
            if run is None:fn=build();run=backend()
            z,pi=run(s,sp,a)
            r=dict(codes=z,prob=pi,q=values(fn,a),seed=s,split=sp,donor=d,protocol=digest(PLAN),
                   **{k:a[k] for k in ('tokens','actions','rewards','states','world')})
            inspect_cell(r,a,*arg)
            write(f,**r)
        with np.load(f) as r:cells[arg]=inspect_cell(r,a,*arg)
        log(f'{s} {sp} {d} first trial verified')
    guard(True)
    assert set((ROOT/'raw').glob('E291-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(cells)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E291','E291')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E291-*.npz'))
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
