from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
N,G,R,L=48,64,1,1
B=G*N
BASE=('DPT','ASTEROID','Replay','Point','Gaussian','GMM4','FM')
ARMS=('Own','Same','Wrong','Empty')
def arms(m):return ARMS+(('Z','Read') if m=='FM' else ())
def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E342']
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
    for m in BASE:
        check()
        f=dest.parent/(dest.name+'-'+m+'.npz')
        if f.exists():
            with np.load(f) as prev:assert prev['signature']==signature and prev['method']==m
            continue
        p=jax.tree.map(j.asarray,serialization.msgpack_restore(b[m].tobytes()))
        data=simulate(p,runner(m),b,seed,m)
        check()
        tmp=f.with_suffix('.tmp')
        with tmp.open('wb') as fh:
            np.savez_compressed(fh,**data,method=m,seed=b['seed'],eval_seed=seed,split=b['split'],
                protocol=b['protocol'],world=b['world'],bank=b['bank'],signature=signature,
                target=target,device=i,uuid=uid)
        tmp.replace(f)
        print(time.strftime('%FT%T'),m,sha(f),flush=True)
def mask(q):
    import jax.numpy as j
    stone=q[:,4:15:5]==0
    potion=q[:,16:39:2]==0
    choices=stone[:,:,None]&j.pad(potion,((0,0),(1,0)),constant_values=True)[:,None]
    return j.pad(choices.reshape(len(q),39),((0,0),(1,0)),constant_values=True)

def start(w,k):
    import jax.numpy as j
    x=w['stones'][:,k]
    return j.concatenate((x,j.ones((len(x),12),j.int32)),1)

def query(w,x,k,t):
    import jax.numpy as j
    b=len(x)
    stone=w['obs'][j.arange(b)[:,None],x[:,:3]].reshape(b,15)
    used=1-x[:,3:]
    potion=j.stack([j.where(used,1.,w['pots'][:,k]/3.-1.),used],-1)
    return j.concatenate((stone,potion.reshape(b,24),j.full((b,1),k/10),j.full((b,1),t/20)),1)

def step(w,x,k,a):
    import jax.numpy as j
    row=j.arange(len(x))
    i=(a-1).clip(0)//13
    p=(a-1).clip(0)%13-1
    slot=p.clip(0)
    node=x[row,i]
    move=(a>0)&(node<8)
    dose=move&(p>=0)&(x[row,3+slot]>0)
    give=move&(p<0)
    nxt=w['moves'][row,node.clip(0,7),w['pots'][row,k,slot]]
    r=j.where(give,w['pay'][row,node.clip(0,7)],0)
    x=x.at[row,i].set(j.where(give,8,j.where(dose,nxt,node)))
    return x.at[row,3+slot].set(j.where(dose,0,x[row,3+slot])),r

def flat(w,end):
    n=R*(L if end else 2)
    v={k:np.repeat(w[k],n*N,axis=0) for k in ('obs','pay')}
    v['moves']=np.repeat(w['moves'][:,None],n,axis=1).reshape(-1,8,6)
    for k,d in (('stones',3),('pots',12)):
        a=w['end_'+k].reshape(-1,1,d) if end else w[k].reshape(-1,9,d)
        v[k]=np.repeat(a,N,axis=0)
    return v
def runner(m):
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
    def trial(p,w,k,slot,seed,memory,pref,empty):
        n=len(memory)
        def body(c,t):
            x,h=c
            q=query(w,x,slot,t).at[:,39].set(k/10.)
            ix=k*20+t
            valid=j.broadcast_to((j.arange(200)<ix)&((~empty)|(j.arange(200)>=180)),(n,200))
            r,a=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed),ix))
            if est is None:z=j.zeros((n,0,1))
            else:
                source=h if pref is None else h.at[:,:180].set(pref)
                args={} if m=='GMM4' else dict(noise=jax.random.normal(r,(n//N,1,69)))
                def draw(hh):
                    return est.apply(p['est'],hh,valid[::N],r,**args)
                z=jax.vmap(draw,in_axes=1,out_axes=1)(source.reshape(n//N,N,200,32)).reshape(n,1,69)
            logits=Policy(40,False).apply(p['policy'],h,valid,q,z)
            noise=j.repeat(jax.random.gumbel(a,(n//N,40)),N,axis=0)
            act=j.argmax(j.where(mask(q),logits+noise,-1e9),axis=-1)
            nxt,reward=step(w,x,slot,act)
            tr=j.concatenate([q,jax.nn.one_hot(act,40),j.full((n,1),t==19),reward[:,None]/15],1)
            return (nxt,h.at[:,ix].set(encode(p['polmem'],tr))),(act,reward)
        (_,h),out=jax.lax.scan(body,(start(w,slot),memory),j.arange(20))
        return h,out
    @jax.jit
    def prefix(p,w,seed):
        def one(mem,k):return trial(p,w,k,k,seed,mem,None,j.array(False))
        return jax.lax.scan(one,j.zeros((G*R*2*N,200,32)),j.arange(9))
    @jax.jit
    def branch(p,w,seed,memory,src,alt,empty):
        h=memory[src]
        return trial(p,w,9,0,seed,h,memory[alt,:180],empty)[1]
    return prefix,branch
def sources(arm):
    # Layout [pair, collection repeat, A/B, actual rule].
    a=np.arange(G*R*2*N).reshape(G,R,2,N)
    ix=np.repeat(a[:,:,0:1,:],L,axis=2).reshape(-1)
    same=ix+N
    wrong=same^1
    src={'Own':ix,'Same':same,'Empty':ix,'Wrong':wrong,'Z':same,'Read':wrong}[arm]
    alt={'Z':wrong,'Read':same}.get(arm,src)
    return src,alt,np.bool_(arm=='Empty')
def simulate(p,run,w,seed,m):
    memory,(act,rew)=run[0](p,flat(w,False),seed)
    data=dict(action=np.asarray(act).transpose(2,0,1),reward=np.asarray(rew).transpose(2,0,1))
    last=flat(w,True)
    for arm in arms(m):
        src,alt,empty=sources(arm)
        a,r=run[1](p,last,seed,memory,src,alt,empty)
        data[arm+'_action']=np.asarray(a).T
        data[arm+'_reward']=np.asarray(r).T
        data[arm+'_source']=np.stack((src,alt))
    return data
if __name__=='__main__':main()
