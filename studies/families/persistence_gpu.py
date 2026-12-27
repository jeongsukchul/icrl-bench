from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from persistence_rules import KINDS,ARMS,DONORS,MOVES,replay

def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E353']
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
    assert sha(Path(__file__).with_name('persistence_rules.py'))==b['helper']
    data={}
    runs={}
    shape=(*b['starts'].shape[:-1],d*10)
    for m in ARMS:
        check()
        f=dest.parent/(dest.name+'-'+m+'.npz')
        if f.exists():
            with np.load(f) as z:
                assert z['signature']==signature and z['method']==m
                data[m]=z['actions'],z['reward']
            continue
        donor,kind=m[0],m[1:]
        params=jax.tree.map(j.asarray,serialization.msgpack_restore(b[kind].tobytes()))
        if kind not in KINDS[:2]:
            frozen=serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes())
            assert set(frozen)=={'est','estmem'}
            params.update(jax.tree.map(j.asarray,frozen))
        src=donor+DONORS[donor]
        force=np.full(shape,-1,np.int32) if m==src else replay(*data[src])
        if kind not in runs:runs[kind]=build(b,d,kind)
        parts=[]
        for block in range(3):
            check()
            sl=slice(16*block,16*(block+1))
            ac,rw=runs[kind](params,force[:,:,sl],b['starts'][:,:,sl],int(b['eval_seed'])+10000*block)
            part=(*shape[:2],16,shape[-1])
            parts.append((np.asarray(ac).reshape(part),np.asarray(rw).reshape(part)))
        a=np.concatenate([p[0] for p in parts],2).astype('u1')
        r=np.concatenate([p[1] for p in parts],2)
        tmp=f.with_suffix('.tmp')
        with tmp.open('wb') as fh:
            np.savez_compressed(fh,signature=signature,uuid=uid,target=target,device=i,method=m,dim=d,seed=s,
                eval_seed=b['eval_seed'],world=b['world'],starts=b['starts'],actions=a,reward=r)
        tmp.replace(f)
        data[m]=a,r
        print(time.strftime('%FT%T'),m,sha(f),flush=True)

def build(b,d,kind):
    import jax
    import jax.numpy as j
    from prefix_model import Agent
    H=d*10
    goals=j.asarray(np.broadcast_to(b['world'][None,:,None,:],(2,len(b['world']),16,2)).reshape(-1,2))
    n=len(goals)
    agent=Agent(kind,2,5,False,H)
    @jax.jit
    def run(p,force,initial,seed):
        key=jax.random.PRNGKey(seed)
        starts=initial.reshape(-1,2)
        fixed=force.reshape(n,H)
        def body(c,t):
            st,pos=c
            clock=j.broadcast_to(j.stack([0.,t/H]),(n,2))
            q=j.concatenate((pos*2./(d-1)-1,clock),1)
            act,proposal=agent.act(p,st,q,jax.random.fold_in(key,t),0,0)
            a=j.where(fixed[:,t]>=0,fixed[:,t],act)
            end=j.clip(pos+j.asarray(MOVES)[a],0,d-1)
            r=j.all(end==goals,1)
            token=j.concatenate([q,jax.nn.one_hot(a,5),end*2./(d-1)-1,j.full((n,1),t==H-1),r[:,None]],1)
            new=agent.update(p,st,0,token,j.ones(n,bool),r,proposal)
            return (new,end),(a,r)
        _,(a,r)=jax.lax.scan(body,(agent.init(n),starts),j.arange(H))
        return a.T,r.T
    return run
if __name__=='__main__':main()
