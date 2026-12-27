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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E333']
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
    from prefix_model import encode,draw
    from prefix_model import encode,draw
    d,s=int(b['dim']),int(b['seed'])
    T=d*400
    x,q,n=b['history'],b['query'],b['lengths']
    N=len(q)
    assert x.shape==(N,2,T,13)
    assert hashlib.sha256(x.tobytes()).hexdigest()==b['tokens']
    noise=np.random.default_rng([2027400332,d,s]).standard_normal((N,32,8,2)).astype('f')
    def run(kind):
        agent=Agent(kind,2,5,False,T)
        slots=1 if kind=='Point' else 8
        p=serialization.msgpack_restore(b[kind].tobytes())
        p.update(serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes()))
        p=jax.tree.map(j.asarray,p)
        @jax.jit
        def infer(p,hist,query,length,eps):
            mask=j.arange(T)<length[:,None]
            z=draw(agent.est,p['est'],encode(p['estmem'],hist),mask,None,256,eps.reshape(16,256,2))
            if slots==1:z=j.broadcast_to(z[:,None],(16,32,1,2))
            else:z=z.reshape(16,32,8,2)
            return z
        @jax.jit
        def policy(p,hist,query,length,z):
            mask=j.arange(T)<length[:,None]
            mem=encode(p['polmem'],hist)
            def probs(u):return jax.nn.softmax(agent.policy.apply(p['policy'],mem,mask,query,u))
            if slots==1:return j.broadcast_to(probs(z[:,0])[:,None],(16,32,5))
            return jax.lax.map(probs,z.swapaxes(0,1)).swapaxes(0,1)
        codes=[];scores=[]
        for start in range(0,N,8):
            check()
            take=np.arange(start,start+8).clip(max=N-1)
            hist=x[take].reshape(16,T,13)
            query=q[take].repeat(2,0)
            length=n[take].repeat(2)
            z=np.asarray(infer(p,hist,query,length,noise[take].repeat(2,0)))
            codes.append(z.reshape(8,2,32,slots,2))
            paired=np.asarray(policy(p,hist,query,length,z)).reshape(8,2,32,5)
            cross=np.asarray(policy(p,hist,query,length,z[np.arange(16)^1])).reshape(8,2,32,5)
            fixed=np.broadcast_to(query[:,None,None,:2],z.shape)
            edit=fixed.copy()
            edit[::2]+=(z[1::2]-z[1::2].mean(2,keepdims=True))
            moved=np.asarray(policy(p,hist[np.arange(16)|1],query,length,edit)).reshape(8,2,32,5)
            scores.append(np.concatenate([paired,cross,moved],axis=1))
        print(time.strftime('%FT%T'),kind,'natural and crossed queries',flush=True)
        return np.concatenate(codes)[:N],np.concatenate(scores)[:N]
    outputs={}
    for m in ('Point','Gaussian8','FM8'):
        outputs['z'+m],outputs['p'+m]=run(m)
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,signature=signature,uuid=uid,device=i,dim=d,seed=s,index=b['index'],**outputs)
    tmp.replace(dest)
    print(time.strftime('%FT%T'),dest.name,sha(dest),flush=True)
if __name__=='__main__':main()
