from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from recovery_gpu import runner,flat,start,query,sources,N,G
from selection_gpu import records,probability
B=G*N
from continuity_rules import BASE,arms,assign

def planner():
    import ctypes as ct,tempfile
    with tempfile.TemporaryDirectory() as tmp:
        lib=tmp+'/score.so'
        sub.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(Path(__file__).with_name('scarcity.cpp')),'-o',lib],check=True)
        fn=ct.CDLL(lib).scarcity
        fn.argtypes=[ct.c_int]+[ct.c_void_p]*5
        fn.restype=None
        return fn

def continuation():
    import jax,jax.numpy as j
    from recovery_gpu import mask,step
    from prefix_model import Policy,encode

    @jax.jit
    def run(p,w,tok,z,first,indices,key):
        n=len(tok)
        mem=j.pad(encode(p['polmem'],tok),((0,0),(0,20),(0,0)))
        row=j.arange(n)
        def body(c,t):
            x,h=c
            q=query(w,x,0,t).at[:,39].set(.9)
            def act():
                valid=j.broadcast_to(j.arange(200)<(180+t),(n,200))
                context=z[row,indices[:,t],None] if z.shape[2] else j.zeros((n,0,1))
                logits=Policy(40,False).apply(p['policy'],h,valid,q,context)
                return jax.random.categorical(jax.random.fold_in(key,t),j.where(mask(q),logits,-1e9)).astype(j.int32)
            a=jax.lax.cond(t==0,lambda:first,act)
            nxt,r=step(w,x,0,a)
            tr=j.concatenate([q,jax.nn.one_hot(a,40),j.full((n,1),t==19),r[:,None]/15],1)
            return (nxt,h.at[:,180+t].set(encode(p['polmem'],tr))),(a,r)
        _,(a,r)=jax.lax.scan(body,(start(w,0),mem),j.arange(20))
        return a.T,r.T
    return run

def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E348']
    def check():
        if any((d/f).exists() for d in dirs for f in ('STOP','PAUSE')) or (not rem and (repo/'research/PAUSE_AUTONOMY').exists()):raise SystemExit(8)
    def get(*args):return sub.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True).strip()
    def idle(i):
        uid,name,mem,util=map(str.strip,get('-i',str(i),'--query-gpu=uuid,name,memory.used,utilization.gpu').split(','))
        if not (name=='NVIDIA RTX A6000' if rem else 'V100' in name):return
        if int(mem)<128 and not int(util) and not get('-i',uid,'--query-compute-apps=pid'):return uid
    check()
    gate=dest.with_suffix('.lock').open('a')
    fcntl.flock(gate,fcntl.LOCK_NB|fcntl.LOCK_EX)
    if dest.exists():
        with np.load(dest) as z:assert z['signature'].item()==signature
        print('cached',sha(dest),flush=True);return
    for i in ([3,1,2] if rem else [0,2,4,7,1,5,6]):
        uid=idle(i)
        if not uid:continue
        locks=[home/f'.icrl-{uid}.lock']
        locks+=([home/f'safe-rl-bench-paired-20261213/logs/{uid}.lock'] if rem else
                [repo/'runs/darkpoint_strict/logs'/f'{uid}.lock',repo/b.parent/'logs'/f'gpu.{uid}.lock'])
        handles=[]
        try:
            for p in locks:
                handles.append(p.open('a'));fcntl.flock(handles[-1],fcntl.LOCK_NB|fcntl.LOCK_EX)
            time.sleep(1)
            if idle(i)==uid:break
        except BlockingIOError:pass
        for h in handles:h.close()
    else:raise SystemExit(75)
    check()
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    print(time.strftime('%FT%T'),target,i,uid,'PID',os.getpid(),bank.name,flush=True)
    os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_SKIP_CUDA_CONSTRAINTS_CHECK='1')
    import jax
    import jax.numpy as j
    from flax import serialization
    assert sha(Path(__file__).with_name("selection_gpu.py"))==np.load(bank)["helper"]
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    with np.load(bank) as a:b=dict(a)
    assert sha(Path(__file__).with_name('prefix_model.py'))==b['modelcode']
    seed=int(b['eval_seed'])
    def load(m):
        return jax.tree.map(j.asarray,serialization.msgpack_restore(b[m].tobytes()))
    first,last=flat(b,False),flat(b,True)
    collect=runner('DPT')
    # ASTEROID and DPT share the direct policy architecture. Collect separately.

    src=sources('Same')[0]
    histories=[]
    for method in BASE[:2]:
        check()
        _,(act,reward)=collect[0](load(method),first,seed)
        histories.append((act[:,:,src].reshape(180,B),reward[:,:,src].reshape(180,B)))
    pre={k:v[src] for k,v in first.items()}
    tokens=[records(pre,a) for a,_ in histories]
    carrier=dict(action=np.stack([np.asarray(a.T) for a,_ in histories]),
                 reward=np.stack([np.asarray(r.T) for _,r in histories]))
    q=query({k:j.asarray(v) for k,v in last.items()},start({k:j.asarray(v) for k,v in last.items()},0),0,0).at[:,39].set(.9)
    public=np.stack([np.asarray(t) for t in tokens])
    from scarcity_public import public_graph,solve
    solver=planner()
    score=np.stack([solve(solver,*public_graph(t,np.asarray(q)))[0] for t in public])
    run=continuation()
    device_end=jax.tree.map(j.asarray,last)
    for m in BASE:
        check()
        f=dest.parent/(dest.name+'-'+m+'.npz')
        if f.exists():
            with np.load(f) as prev:assert prev['signature']==signature and prev['method']==m
            continue
        p=load(m)
        fn=probability(m)
        both=[fn(p,t,q,seed+100) for t in tokens]
        data={key:np.stack([np.asarray(x[key]) for x in both]) for key in both[0]}
        data.pop('swap',None)
        data['score']=score
        for h,tok in enumerate(tokens):
            first,ids=assign(data['pi'][h],score[h],seed,h)
            zs=data['z'][h] if 'z' in data else np.zeros((B,1,0),np.float32)
            key=jax.random.fold_in(jax.random.PRNGKey(seed+200),h)
            for arm in arms(m):
                check()
                a,r=run(p,device_end,tok,zs,first[arm],ids[arm],key)
                for name,x in [('action',a),('reward',r),('index',ids[arm])]:
                    data.setdefault(arm+'_'+name,[]).append(np.asarray(x))
        if m=='DPT':
            data.update(tokens=public,query=np.asarray(q))
        data.update(carrier)
        check()
        tmp=f.with_suffix('.tmp')
        with tmp.open('wb') as fh:
            np.savez_compressed(fh,**data,method=m,seed=b['seed'],eval_seed=seed,split=b['split'],
                protocol=b['protocol'],world=b['world'],bank=b['bank'],signature=signature,
                target=target,device=i,uuid=uid)
        tmp.replace(f)
        print(time.strftime('%FT%T'),m,sha(f),flush=True)

if __name__=='__main__':main()
