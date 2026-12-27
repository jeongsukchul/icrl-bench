from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from recovery_gpu import flat,start,query,mask,step,N,G
from reveal_rules import BASE,arms,match
B=G*N

def collector():
    import jax,jax.numpy as j
    from prefix_model import Policy,encode
    policy=Policy(40,False)
    @jax.jit
    def run(p,w,key):
        def episode(mem,k):
            def body(c,t):
                x,h=c
                ix=20*k+t
                q=query(w,x,k,t)
                valid=j.broadcast_to(j.arange(200)<ix,(B,200))
                logits=policy.apply(p['policy'],h,valid,q,j.zeros((B,0,1)))
                rand=jax.random.gumbel(jax.random.fold_in(key,ix),(G,40))
                a=j.argmax(j.where(mask(q),logits+j.repeat(rand,N,0),-1e9),-1).astype(j.int32)
                nxt,r=step(w,x,k,a)
                tok=j.concatenate([q,jax.nn.one_hot(a,40),j.full((B,1),t==19),r[:,None]/15],1)
                return (nxt,h.at[:,ix].set(encode(p['polmem'],tok))),tok
            (_,h),rows=jax.lax.scan(body,(start(w,k),mem),j.arange(20))
            return h,rows
        _,rows=jax.lax.scan(episode,j.zeros((B,200,32)),j.arange(2))
        return rows.reshape(40,B,83).transpose(1,0,2)
    return run

def branches(m):
    import jax,jax.numpy as j
    from prefix_model import Policy,Estimator,encode
    policy=Policy(40,False)
    est=Estimator(m,69) if m in BASE[2:] else None
    @jax.jit
    def run(p,w,tok,direct,latent,key,noise):
        h0=encode(p['polmem'],tok)
        mem=j.pad(h0[direct],((0,0),(0,160),(0,0)))
        def decision(h,x,t,eps):
            q=query(w,x,0,t).at[:,39].set(.2)
            valid=j.broadcast_to(j.arange(200)<(40+t),(B,200))
            z=j.zeros((B,0,1))
            if est is not None:
                source=h.at[:,:40].set(h0[latent])
                z=est.apply(p['est'],source,valid,key,noise=j.repeat(eps,N,0)[:,None])
            logits=policy.apply(p['policy'],h,valid,q,z)
            return q,j.where(mask(q),logits,-1e9),z
        def body(c,t):
            x,h=c
            q,l,z=decision(h,x,t,noise[t])
            rand=jax.random.gumbel(jax.random.fold_in(key,t),(G,40))
            a=j.argmax(l+j.repeat(rand,N,0),-1).astype(j.int32)
            nxt,r=step(w,x,0,a)
            tr=j.concatenate([q,jax.nn.one_hot(a,40),j.full((B,1),t==19),r[:,None]/15],1)
            return (nxt,h.at[:,40+t].set(encode(p['polmem'],tr))),(a,r,jax.nn.softmax(l),z)
        init=start(w,0)
        _,(a,r,probs,z)=jax.lax.scan(body,(init,mem),j.arange(20))
        _,nl,nz=decision(mem,init,0,noise[20])
        return a.T,r.T,probs[0],z[0],jax.nn.softmax(nl),nz
    return run

def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E350']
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
    assert sha(Path(__file__).with_name("reveal_rules.py"))==np.load(bank)["helper"]
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    with np.load(bank) as a:b=dict(a)
    assert sha(Path(__file__).with_name('prefix_model.py'))==b['modelcode']
    seed=int(b['eval_seed'])
    def load(m):
        return jax.tree.map(j.asarray,serialization.msgpack_restore(b[m].tobytes()))
    last=flat(b,True)
    pre={k:np.repeat(b[k],N,axis=0) for k in ('obs','pay')}
    pre['moves']=b['moves'].reshape(B,8,6)
    for k in ('stones','pots'):
        pre[k]=np.repeat(b[k][:,0,1,:2],N,axis=0)
    collect=collector()
    tokens=[]
    partners=[]
    flags=[]
    for h,m in enumerate(BASE[:2]):
        check()
        tok=np.asarray(collect(load(m),pre,jax.random.fold_in(jax.random.PRNGKey(seed),h)))
        ix,yes=match(tok)
        tokens.append(tok);partners.append(ix);flags.append(yes)
    carrier=dict(partner=np.stack(partners),diverged=np.stack(flags))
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
            noise=np.random.default_rng([seed,h,350]).standard_normal((21,G,69),dtype=np.float32)
            key=jax.random.fold_in(jax.random.PRNGKey(seed+200),h)
            for arm in arms(m):
                check()
                direct=partners[h] if arm in ('Read','Both') else np.arange(B)
                latent=partners[h] if arm in ('Z','Both') else np.arange(B)
                a,r,pr,z,npr,nz=fn(p,last,tok,direct,latent,key,noise)
                for k,v in [('action',a),('reward',r),('prob',pr)]:
                    data.setdefault(arm+'_'+k,[]).append(np.asarray(v))
                if m in BASE[2:]:
                    data.setdefault(arm+'_z',[]).append(np.asarray(z[:,0]))
                    if arm=='Same':
                        data.setdefault('noise_z',[]).append(np.asarray(nz[:,0]))
                        data.setdefault('noise_prob',[]).append(np.asarray(npr))
        if m=='DPT':data['tokens']=np.stack(tokens)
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
