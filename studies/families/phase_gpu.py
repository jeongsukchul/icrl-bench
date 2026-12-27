from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E329']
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
    d,s=int(b['dim']),int(b['seed'])
    n=2*len(b['world'])
    h=10*d
    goal=j.tile(j.asarray(b['world'],dtype=j.int32),(2,1))
    starts=j.asarray(b['starts'].reshape(n,40,2),dtype=j.int32)
    def make(kind):
        @jax.jit
        def run(params,after,goals,start):
            agent=Agent(kind,2,5,False,h*40)
            policy=agent.policy
            def step(carry,t):
                mem,pos=carry
                ep=t//h
                pos=j.where(t%h==0,start[:,ep],pos)
                time=j.broadcast_to(j.stack([ep/40,(t%h)/h]),(n,2))
                q=j.concatenate([pos*2./(d-1)-1,time],1)
                key=jax.random.fold_in(jax.random.PRNGKey(2026125324+s),t)
                # first stores the episode index only after a reward has been observed.
                collapse=((mem[2]>=0)==after)[:,None,None]
                class Screen:
                    continuous=False
                    def apply(self,p,history,mask,query,z):
                        assert z.shape[1]==8
                        tokens=j.where(collapse,j.broadcast_to(z[:,:1],z.shape),z)
                        return policy.apply(p,history,mask,query,tokens)
                agent.policy=Screen()
                act,proposal=agent.act(params,mem,q,key,ep,0)
                agent.policy=policy
                dst=j.clip(pos+j.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[act],0,d-1)
                r=j.all(dst==goals,1)
                done=j.full((n,1),t%h==h-1)
                x=j.concatenate([q,jax.nn.one_hot(act,5),dst*2./(d-1)-1,done,r[:,None]],1)
                new=agent.update(params,mem,ep,x,j.ones(n,bool),r,proposal)
                return (new,dst),(act,r)
            return jax.lax.scan(step,(agent.init(n),start[:,0]),j.arange(40*h))[1]
        return run
    for kind in ('FM8','Gaussian8'):
        run=make(kind)
        for after in (True,False):
            check()
            method=kind+('After' if after else 'Before')
            f=dest.parent/(dest.name+'-'+method+'.npz')
            if f.exists():
                with np.load(f) as a:assert a['signature']==signature and a['method']==method
                continue
            params=jax.tree.map(j.asarray,serialization.msgpack_restore(b[kind].tobytes()))
            if kind not in ('DPT','ASTEROID'):
                frozen=serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes())
                assert set(frozen)=={'est','estmem'}
                params.update(jax.tree.map(j.asarray,frozen))
            act,r=run(params,j.bool_(after),goal,starts)
            shape=(2,n//2,40,h)
            tmp=f.with_suffix('.tmp')
            with tmp.open('wb') as fh:
                np.savez_compressed(fh,signature=signature,uuid=uid,device=i,method=method,dim=d,seed=s,
                    world=b['world'],starts=b['starts'],actions=np.asarray(act).T.reshape(shape).astype(np.uint8),
                    reward=np.asarray(r).T.reshape(shape).sum(-1))
            tmp.replace(f)
            print(time.strftime('%FT%T'),method,sha(f),flush=True)
if __name__=='__main__':main()
