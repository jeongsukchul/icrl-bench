from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from temporal_rules import ARMS,KINDS,MOVES,eligible

def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E354']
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
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    with np.load(bank) as a:b=dict(a)
    assert sha(Path(__file__).with_name('prefix_model.py'))==b['modelcode']
    d,s=int(b['dim']),int(b['seed'])
    assert sha(Path(__file__).with_name('temporal_rules.py'))==b['helper']
    from persistence_gpu import build as original
    for name in ['persistence_gpu','persistence_rules']:
        assert sha(Path(__file__).with_name(name+'.py'))==b[name]
    def load(kind):
        params=serialization.msgpack_restore(b[kind].tobytes())
        if kind not in KINDS[:2]:
            frozen=serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes())
            assert set(frozen)=={'est','estmem'}
            params.update(frozen)
        return jax.tree.map(j.asarray,params)
    assert target==b['old_target']
    prior=b['old_actions']
    base=original(b,d,'FM8')
    ac,rw=base(load('FM8'),np.full(prior.shape,-1,np.int32),b['old_start'],int(b['old_seed']))
    old=np.asarray(ac).reshape(prior.shape).astype('u1')
    np.testing.assert_array_equal(old,prior)
    np.testing.assert_array_equal(np.asarray(rw).reshape(prior.shape),b['old_rewards'])
    proof=hashlib.sha256(old.tobytes()).hexdigest()
    print('E353 exact replay',prior.size,proof,flush=True)
    runs={}
    shape=(*b['starts'].shape[:-1],d*10)
    for m,(kind,mode) in ARMS.items():
        check()
        f=dest.parent/(dest.name+'-'+m+'.npz')
        if f.exists():
            with np.load(f) as z:assert z['signature']==signature and z['method']==m and z['proof']==proof
            continue
        params=load(kind)
        if kind not in runs:runs[kind]=build(b,d,kind)
        parts=[]
        for block in range(3):
            check()
            sl=slice(16*block,16*(block+1))
            ac,rw,z=runs[kind](params,mode,b['starts'][:,:,sl],int(b['eval_seed'])+10000*block)
            part=(*shape[:2],16,shape[-1])
            parts.append((np.asarray(ac).reshape(part),np.asarray(rw).reshape(part),np.asarray(z).reshape(*part[:-1],32,*z.shape[-2:])))
        a,r,y=[np.concatenate(v,axis=2) for v in zip(*parts)]
        valid=eligible(r)<=shape[-1]-32
        tmp=f.with_suffix('.tmp')
        with tmp.open('wb') as fh:
            np.savez_compressed(fh,signature=signature,uuid=uid,target=target,device=i,method=m,dim=d,seed=s,
                eval_seed=b['eval_seed'],world=b['world'],starts=b['starts'],actions=a.astype('u1'),reward=r,
                proof=proof,samples=y[valid])
        tmp.replace(f)
        print(time.strftime('%FT%T'),m,sha(f),flush=True)

def build(b,d,kind):
    import jax
    import jax.numpy as j
    from prefix_model import Agent,draw
    H=d*10
    goals=j.asarray(np.broadcast_to(b['world'][None,:,None,:],(2,len(b['world']),16,2)).reshape(-1,2))
    n=len(goals)
    agent=Agent(kind,2,5,False,H)
    @jax.jit
    def run(p,mode,initial,seed):
        key=jax.random.PRNGKey(seed)
        starts=initial.reshape(-1,2)
        def body(c,t):
            st,pos,first,stored=c
            mem,num=st[:2]
            clock=j.broadcast_to(j.stack([0.,t/H]),(n,2))
            q=j.concatenate((pos*2./(d-1)-1,clock),1)
            ek,ak=jax.random.split(jax.random.fold_in(key,t))
            mask=j.arange(H)[None]<num[:,None]
            eps=jax.random.normal(ek,stored.shape)
            seen=first>=0
            save=(t==0)|(first==t-1)
            stored=j.where(save[:,None,None],eps,stored)
            fixed=j.where(seen,(mode==1)|(mode==3),mode==4)
            eps=j.where(fixed[:,None,None],stored,eps)
            z=draw(agent.est,p.get('est'),mem[:,:,32:],mask,ek,agent.count,eps)
            logits=agent.policy.apply(p['policy'],mem[:,:,:32],mask,q,z)
            a=j.where(seen&((mode==2)|(mode==3)),j.argmax(logits,-1),jax.random.categorical(ak,logits))
            end=j.clip(pos+j.asarray(MOVES)[a],0,d-1)
            r=j.all(end==goals,1)
            token=j.concatenate([q,jax.nn.one_hot(a,5),end*2./(d-1)-1,j.full((n,1),t==H-1),r[:,None]],1)
            new=agent.update(p,st,0,token,j.ones(n,bool),r,(eps,z))
            return (new,end,j.where(r&~seen,t,first),stored),(a,r,z)
        init=(agent.init(n),starts,j.full((n,),-1,j.int32),j.zeros((n,agent.count,2)))
        (_,_,hit,_),(a,r,z)=jax.lax.scan(body,init,j.arange(H))
        idx=(hit[:,None]+1+j.arange(32)).clip(max=H-1)
        return a.T,r.T,z[idx,j.arange(n)[:,None]]
    return run
if __name__=='__main__':main()
