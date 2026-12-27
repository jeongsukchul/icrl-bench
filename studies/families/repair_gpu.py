from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target=='a6000'
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E330']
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
    assert d==20 and s in (42,44)
    from prefix_model import draw
    for kind in ('FM8','Gaussian8'):
        check()
        method=kind+'After'
        f=dest.parent/(dest.name+'-'+method+'.npz')
        if f.exists():
            with np.load(f) as a:assert a['signature']==signature and a['method']==method
            continue
        ids=np.flatnonzero(b[kind+'repair'])
        assert len(ids)=={('FM8',42):12,('FM8',44):12,('Gaussian8',42):18,('Gaussian8',44):9}[kind,s]
        n=len(ids)
        full=b[kind+'ref'].reshape(160,8000)
        given=b[kind+'prev'].reshape(160,8000).copy()
        given[b[kind+'miss']]=full[b[kind+'miss']]
        params=serialization.msgpack_restore(b[kind].tobytes())
        params.update(serialization.msgpack_restore(b['Fit'+kind[:-1]].tobytes()))
        ag=Agent(kind,2,5,False,8000)
        @jax.jit
        def run(p,idx,original,goals,starts):
            def step(carry,t):
                mem,pos=carry
                ep=t//200
                pos=j.where(t%200==0,starts[:,ep],pos)
                clock=j.broadcast_to(j.stack([ep/40,(t%200)/200]),(n,2))
                q=j.concatenate([pos*2./19-1,clock],1)
                active=mem[2]>=0
                def decide(_):
                    key,ak=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(2026125324+s),t))
                    eps=jax.random.normal(key,(160,8,2))[idx]
                    mask=j.arange(8000)[None]<mem[1][:,None]
                    z=draw(ag.est,p['est'],mem[0][:,:,32:],mask,key,8,eps)
                    logits=ag.policy.apply(p['policy'],mem[0][:,:,:32],mask,q,j.broadcast_to(z[:,:1],z.shape))
                    return j.argmax(logits+jax.random.gumbel(ak,(160,5))[idx],axis=-1).astype(j.int32)
                recorded=original[:,t].astype(j.int32)
                candidate=jax.lax.cond(j.any(active),decide,lambda _:recorded,None)
                act=j.where(active,candidate,recorded)
                dst=j.clip(pos+j.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[act],0,19)
                reward=(dst==goals).all(1)
                x=j.concatenate([q,jax.nn.one_hot(act,5),dst*2./19-1,j.full((n,1),t%200==199),reward[:,None]],1)
                # The zero placeholders are unused. Mode zero always uses fresh samples.
                new=ag.update(p,mem,ep,x,j.ones(n,bool),reward,(mem[3],mem[4]))
                return (new,dst),(act,active)
            return jax.lax.scan(step,(ag.init(n),starts[:,0]),j.arange(8000))[1]
        grid=np.tile(b['world'],(2,1)).astype('i')
        starts=b['starts'].reshape(160,40,2).astype('i')
        act,used=run(params,ids.astype('i'),full[ids],grid[ids],starts[ids])
        np.testing.assert_array_equal(np.asarray(used).T,np.arange(8000)[None]>=b[kind+'first'][ids,None])
        given[ids]=np.asarray(act).T
        pos=starts.copy()
        reward=np.zeros((160,40),int)
        for u in given.reshape(160,40,200).transpose(2,0,1):
            pos=(pos+np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[u]).clip(0,19)
            reward+=(pos==grid[:,None]).all(-1)
        tmp=f.with_suffix('.tmp')
        with tmp.open('wb') as fh:
            np.savez_compressed(fh,signature=signature,uuid=uid,device=i,method=method,dim=d,seed=s,
                world=b['world'],starts=b['starts'],actions=given.reshape(2,80,40,200),
                reward=reward.reshape(2,80,40),repaired=ids,active=np.asarray(used).T)
        tmp.replace(f)
        print(time.strftime('%FT%T'),method,len(ids),sha(f),flush=True)
if __name__=='__main__':main()
