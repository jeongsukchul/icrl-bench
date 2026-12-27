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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E340']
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
    n=6*len(b['world'])
    h=10*d
    goal=j.tile(j.asarray(b['world'],dtype=j.int32),(6,1))
    starts=j.asarray(b['starts'].reshape(n,40,2),dtype=j.int32)
    from prefix_model import append,encode,Policy
    es=int(b['eval_seed'])
    assert d==20 and h==200 and n==480
    policy=Policy(5,False)
    @jax.jit
    def run(params,replay,cutoff,goals,start):
        # Both arms share the same executable. Never discard stored transitions.
        def step(carry,t):
            history,pos=carry
            ep=t//h
            pos=j.where(t%h==0,start[:,ep],pos)
            clock=j.broadcast_to(j.stack([ep/40,(t%h)/h]),(n,2))
            q=j.concatenate([pos*2./(d-1)-1,clock],1)
            key=jax.random.fold_in(jax.random.PRNGKey(es+s),t)
            _,ak=jax.random.split(key)
            mem,num=history
            copied=ep<cutoff
            index=j.arange(40*h)[None]
            mask=(index<num[:,None])
            logits=policy.apply(params['policy'],mem,mask,q,j.zeros((n,0,1)))
            act=j.where(copied,replay[:,t].astype(j.int32),jax.random.categorical(ak,logits))
            end=j.clip(pos+j.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[act],0,d-1)
            reward=j.all(end==goals,1)
            done=j.full((n,1),t%h==h-1)
            token=j.concatenate([q,jax.nn.one_hot(act,5),end*2./(d-1)-1,done,reward[:,None]],1)
            new=append(history,encode(params['polmem'],token),j.ones(n,bool))
            return (new,end),(act,reward,copied,num)
        init=(j.zeros((n,40*h,32)),j.zeros(n,j.int32))
        return jax.lax.scan(step,(init,start[:,0]),j.arange(40*h))[1]
    for kind in ('DPT','ASTEROID'):
        params=jax.tree.map(j.asarray,serialization.msgpack_restore(b[kind].tobytes()))
        for intervene in (False,True):
            check()
            method=kind+'From'+('Restore' if intervene else 'Full')
            f=dest.parent/(dest.name+'-'+method+'.npz')
            if f.exists():
                with np.load(f) as a:assert a['signature']==signature and a['method']==method
                continue
            act,reward,copied,num=run(params,j.asarray(b['prefix'][int(intervene)].reshape(n,-1)),j.asarray(b['cut'].reshape(n)),goal,starts)
            shape=(3,2,80,40,h)
            def asarray(x,dtype):
                return np.asarray(x).T.reshape(shape).astype(dtype)
            tmp=f.with_suffix('.tmp')
            with tmp.open('wb') as fh:
                np.savez_compressed(fh,signature=signature,target=target,uuid=uid,device=i,method=method,dim=d,seed=s,
                    eval_seed=es,world=b['world'],starts=b['starts'],actions=asarray(act,'u1'),
                    reward=asarray(reward,'i2').sum(-1),cut=b['cut'],copied=asarray(copied,bool),right=asarray(num,'i2'))
            tmp.replace(f)
            print(time.strftime('%FT%T'),method,sha(f),flush=True)
if __name__=='__main__':main()
