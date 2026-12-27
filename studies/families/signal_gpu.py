from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from recovery_gpu import runner,flat,mask,start,query,step,sources,N,G,R,L
B=G*N
BASE=('DPT','ASTEROID','Replay','Point','Gaussian','GMM4','FM')
def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E344']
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
    from prefix_model import Agent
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
    truth=j.asarray(b['world'].reshape(B,1,69))
    for m in BASE:
        check()
        f=dest.parent/(dest.name+'-'+m+'.npz')
        if f.exists():
            with np.load(f) as prev:assert prev['signature']==signature and prev['method']==m
            continue
        p=load(m)
        fn=probability(m)
        both=[fn(p,t,q,truth,seed+100) for t in tokens]
        data={key:np.stack([np.asarray(x[key]) for x in both]) for key in both[0]}
        data.update(carrier)
        check()
        tmp=f.with_suffix('.tmp')
        with tmp.open('wb') as fh:
            np.savez_compressed(fh,**data,method=m,seed=b['seed'],eval_seed=seed,split=b['split'],
                protocol=b['protocol'],world=b['world'],bank=b['bank'],signature=signature,
                target=target,device=i,uuid=uid)
        tmp.replace(f)
        print(time.strftime('%FT%T'),m,sha(f),flush=True)

def probability(m):
    import jax,jax.numpy as j
    from prefix_model import Policy,Estimator,encode
    import flax.linen as nn
    from prefix_model import Read
    class Mixture(nn.Module):
        d:int
        @nn.compact
        def __call__(self,mem,mask,rng,target=None):
            heads=self.param('query',nn.initializers.normal(.1),(1,4,32))
            h=Read()(j.broadcast_to(heads,(len(mem),4,32)),mem,mask)
            x=nn.silu(nn.Dense(96)(h.reshape(len(mem),-1)))
            x=nn.silu(nn.Dense(96)(x))
            stats=nn.Dense(4*(1+2*self.d))(x).reshape(len(mem),4,-1)
            p=stats[:,:,0]
            mu,ls=j.split(stats[:,:,1:],2,-1)
            ls=ls.clip(-4,1)
            if target is not None:
                comp=-(ls+.5*((mu-target[:,None])*j.exp(-ls))**2).sum(-1)
                return -jax.scipy.special.logsumexp(jax.nn.log_softmax(p)+comp,axis=1).mean()/self.d
            a,b=jax.random.split(rng)
            index=jax.random.categorical(a,p)
            return (mu+j.exp(ls)*jax.random.normal(b,mu.shape))[j.arange(len(mem)),index,None]

    est=Mixture(69) if m=='GMM4' else Estimator(m,69) if m in BASE[3:] else None
    @jax.jit
    def evaluate(p,tok,q,truth,seed):
        mem=encode(p['polmem'],tok)
        valid=j.ones(mem.shape[:2],bool)
        def pi(z):
            logits=Policy(40,False).apply(p['policy'],mem,valid,q,z)
            return jax.nn.softmax(j.where(mask(q),logits,-1e9))
        if est is None:return {'pi':pi(j.zeros((B,0,1)))[:,None,:]}
        def pair(z):return pi(z),pi(z[j.arange(B)^1])
        def draw(_,n):
            key=jax.random.fold_in(jax.random.PRNGKey(seed),n)
            args={} if m=='GMM4' else dict(noise=jax.random.normal(key,(B,1,69)))
            z=est.apply(p['est'],mem,valid,key,**args)
            return None,(z,*pair(z))
        _,(zs,pis,perms)=jax.lax.scan(draw,None,j.arange(16))
        center=zs.mean(0)
        mean,other=pair(center)
        known,wrong=pair(truth)
        return dict(pi=pis.transpose(1,0,2),swap=perms.transpose(1,0,2),
                    z=zs[:,:,0].transpose(1,0,2),center=center[:,0],
                    mean=mean,other=other,known=known,wrong=wrong)
    return evaluate

def records(pre,acts):
    import jax,jax.numpy as j
    @jax.jit
    def run(w,acts):
        def one(_,k):
            def body(x,t):
                a=acts[20*k+t]
                q=query(w,x,k,t)
                y,r=step(w,x,k,a)
                return y,j.concatenate([q,jax.nn.one_hot(a,40),j.full((B,1),t==19),r[:,None]/15],1)
            return None,jax.lax.scan(body,start(w,k),j.arange(20))[1]
        return jax.lax.scan(one,None,j.arange(9))[1].reshape(180,B,83).transpose(1,0,2)
    return run(pre,acts)
if __name__=='__main__':main()
