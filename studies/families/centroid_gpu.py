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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E331']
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
    from prefix_model import encode,draw
    x,q,count=b['history'],b['query'],b['count']
    n,lenmem,_=x.shape
    assert lenmem==d*400 and n==len(q)==len(count)
    noise=np.random.default_rng([2027400331,d,s]).standard_normal((n,64,9,2)).astype('f')
    def batches(fn,*cols):
        ys=[]
        for pos in range(0,n,16):
            if pos%128==0:check()
            ii=np.minimum(np.arange(pos,pos+16),n-1)
            ys.append(np.asarray(fn(*(j.asarray(z[ii]) for z in cols)))[:n-pos])
        return np.concatenate(ys)
    outputs=[]
    samples=[]
    for kind in ('DPT','ASTEROID','Point','Gaussian8','FM8'):
        check()
        agent=Agent(kind,2,5,False,lenmem)
        params=serialization.msgpack_restore(b[kind].tobytes())
        if kind not in ('DPT','ASTEROID'):
            params.update(serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes()))
        params=jax.tree.map(j.asarray,params)
        if agent.est is not None:
            @jax.jit
            def estimate(hist,length,e):
                mem=encode(params['estmem'],hist)
                mask=j.arange(lenmem)<length[:,None]
                z=draw(agent.est,params['est'],mem,mask,None,576,e.reshape(16,576,2))
                return z
            z=batches(estimate,x,count,noise)
        else:z=np.zeros((n,0,1),'f')
        if kind.endswith('8'):
            z=z.reshape(n,64,9,2)
            samples.append(z)
            center=z[:,:,:8].mean(2,keepdims=True)
            shift=z[:,:,8:]
            residual=z[:,:,:8]-center
            others=residual[b['swap'],np.arange(64)]
            same=lambda v:np.broadcast_to(v,residual.shape)
            z=np.stack([z[:,:,:8],same(center),same(shift),shift+residual,center+others],axis=2)
            @jax.jit
            def score(hist,length,query,z):
                mem=encode(params['polmem'],hist)
                mask=j.arange(lenmem)<length[:,None]
                def one(block):
                    def predict(codes):
                        return jax.nn.softmax(agent.policy.apply(params['policy'],mem,mask,query,codes))
                    return jax.vmap(predict,in_axes=1,out_axes=1)(block)
                return jax.lax.map(one,z.swapaxes(0,1)).transpose(1,0,2,3)
            prob=batches(score,x,count,q,z)
        else:
            @jax.jit
            def single(hist,length,query,z):
                mem=encode(params['polmem'],hist)
                mask=j.arange(lenmem)<length[:,None]
                return jax.nn.softmax(agent.policy.apply(params['policy'],mem,mask,query,z))
            prob=np.broadcast_to(batches(single,x,count,q,z)[:,None,None,:],(n,64,1,5))
        assert np.isfinite(prob).all()
        outputs.append(prob)
        print(time.strftime('%FT%T'),kind,prob.shape,flush=True)
    check()
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as fh:
        np.savez_compressed(fh,signature=signature,uuid=uid,device=i,dim=d,seed=s,
            index=b['index'],count=count,swap=b['swap'],pos=b['pos'],
            z=np.stack(samples,axis=0),prob=np.concatenate(outputs,axis=2))
    tmp.replace(dest)
    print(time.strftime('%FT%T'),dest.name,sha(dest),flush=True)
if __name__=='__main__':main()
