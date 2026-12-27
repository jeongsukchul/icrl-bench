from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from recovery_gpu import runner,flat,start,query,sources,N,G
from selection_gpu import records,probability
B=G*N
from refresh_rules import BASE,arms,surprises

def branches(m):
    import jax,jax.numpy as j
    from recovery_gpu import mask,step
    from prefix_model import Policy,Estimator,encode
    policy=Policy(40,False)
    est=Estimator(m,69) if m in BASE[2:] else None

    def run(p,w,tok,noise,key,refresh):
        n=len(tok)
        mem=j.pad(encode(p['polmem'],tok),((0,0),(0,20),(0,0)))
        def body(c,t):
            x,h=c
            q=query(w,x,0,t).at[:,39].set(.9)
            valid=j.broadcast_to(j.arange(200)<(180+t),(n,200))
            prior=valid&(j.arange(200)<180)
            drop=valid&(j.arange(200)!=179+t)
            def latent(which):
                if est is None:return j.zeros((n,0,1))
                return est.apply(p['est'],h,which,key,noise=noise[t,:,None,:])
            def logits(z,which):
                l=policy.apply(p['policy'],h,which,q,z)
                return j.where(mask(q),l,-1e9)
            updated=latent(valid)
            current=logits(updated,valid)
            if refresh:
                selected=current
                diagnostic={}
            else:
                selected=logits(latent(prior),valid)
                diagnostic=dict(query=q,fixed=jax.nn.softmax(selected),fresh=jax.nn.softmax(current),
                                without_direct=jax.nn.softmax(logits(updated,drop)),
                                without_latent=jax.nn.softmax(logits(latent(drop),valid)))
            a=jax.random.categorical(jax.random.fold_in(key,t),selected).astype(j.int32)
            nxt,r=step(w,x,0,a)
            tr=j.concatenate([q,jax.nn.one_hot(a,40),j.full((n,1),t==19),r[:,None]/15],1)
            return (nxt,h.at[:,180+t].set(encode(p['polmem'],tr))),(a,r,diagnostic)
        _,(a,r,diag)=jax.lax.scan(body,(start(w,0),mem),j.arange(20))
        return a.T,r.T,jax.tree.map(lambda x:x.swapaxes(0,1),diag)
    return jax.jit(run,static_argnums=5)

def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E349']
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
    public=np.stack([np.asarray(t) for t in tokens])
    device_end=jax.tree.map(j.asarray,last)
    for m in BASE:
        check()
        f=dest.parent/(dest.name+'-'+m+'.npz')
        if f.exists():
            with np.load(f) as prev:assert prev['signature']==signature and prev['method']==m
            continue
        p=load(m)
        fn=branches(m)
        data={}
        for h,tok in enumerate(tokens):
            rng=np.random.default_rng([seed,h,349])
            ids=rng.integers(16,size=(20,B),dtype=np.int32)
            bank=rng.standard_normal((16,B,69),dtype=np.float32)
            noise=j.asarray(bank[ids,np.arange(B)])
            key=jax.random.fold_in(jax.random.PRNGKey(seed+200),h)
            for arm in arms(m):
                check()
                a,r,diag=fn(p,device_end,tok,noise,key,arm=='F')
                data.setdefault(arm+'_action',[]).append(np.asarray(a))
                data.setdefault(arm+'_reward',[]).append(np.asarray(r))
                if arm=='U':
                    for k,v in diag.items():data.setdefault(k,[]).append(np.asarray(v))
                    event=surprises(public[h],data['query'][h],np.asarray(a))
                    data.setdefault('event',[]).append(event)
        if m=='DPT':data['tokens']=public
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
