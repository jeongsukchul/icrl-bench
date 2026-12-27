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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E334']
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
    d,s,es=map(int,(b['dim'],b['seed'],b['eval_seed']))
    h=d*10
    T=h*40
    moves=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
    def weights(kind):
        p=serialization.msgpack_restore(b[kind].tobytes())
        if kind not in ('DPT','ASTEROID'):
            p.update(serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes()))
        return jax.tree.map(j.asarray,p)
    @jax.jit
    def walk(seed):
        def step(t):
            key=jax.random.fold_in(jax.random.PRNGKey(seed),t)
            return jax.random.randint(key,(64,),0,5)
        return jax.vmap(step)(j.arange(T)).T
    @jax.jit
    def schedule():
        def pick(update):
            rowkey,tkey=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(s),update+300))
            def sample(cap,online):
                rows=jax.random.randint(rowkey,(64,),0,cap)
                lo=rows//32*h if online else j.zeros(64,j.int32)
                times=jax.random.randint(tkey,(64,),lo,lo+(h if online else T))
                return j.stack([rows,times],1)
            return sample(512,False),sample(32*(1+update//100),True)
        return jax.vmap(pick)(j.arange(4000))
    archive=np.concatenate([np.asarray(walk(s*1000+i)) for i in range(0,512,64)]).astype('u1')
    offline,online=map(np.asarray,schedule())
    ntest=len(b['test'])
    rng=np.random.default_rng([es,d,s])
    fresh=rng.integers(5,size=(512,T),dtype=np.uint8)
    test=rng.integers(5,size=(ntest,T),dtype=np.uint8)
    ood=rng.integers(d,size=(ntest,40,2),dtype=np.int32)
    u=np.concatenate([archive,fresh,test,test])
    goals=np.concatenate([b['train'],b['train'],b['test'],b['test']])
    starts=np.zeros((len(u),40,2),'i');starts[-ntest:]=ood
    pos=starts.copy();after=np.empty((len(u),40,h,2),'i')
    for t in range(h):
        pos=(pos+moves[u[:,t::h]]).clip(0,d-1)
        after[:,:,t]=pos
    after=after.reshape(len(u),T,2)
    hit=(after==goals[:,None]).all(2)
    first=np.where(hit.any(1),hit.argmax(1)+1,T+1)
    ids=np.flatnonzero((first<=T)&(first%h!=0))
    counts=first[ids].astype('i')
    q=np.column_stack((goals[ids]*2/(d-1)-1,counts//h/40,counts%h/h)).astype('f')
    x=np.zeros((len(ids),T,13),'f')
    for ii,row in enumerate(ids):
        L=counts[ii];t=np.arange(L)
        before=np.roll(after[row,:L],1,axis=0)
        before[::h]=starts[row,:(L+h-1)//h]
        x[ii,:L]=np.column_stack((before*2/(d-1)-1,t//h/40,t%h/h,np.eye(5)[u[row,:L]],
                                   after[row,:L]*2/(d-1)-1,t%h==h-1,hit[row,:L]))
    eps=np.random.default_rng([2027400334,d,s]).standard_normal((len(ids),8,8,2)).astype('f')
    print(time.strftime('%FT%T'),'eligible',len(ids),flush=True)
    def measure(kind):
        agent=Agent(kind,2,5,False,T)
        @jax.jit
        def predict(p,hist,query,length,e):
            mask=j.arange(T)<length[:,None]
            mem=encode(p['polmem'],hist)
            def probs(z):return jax.nn.softmax(agent.policy.apply(p['policy'],mem,mask,query,z))
            if agent.est is None:return j.broadcast_to(probs(j.zeros((16,0,1)))[:,None,:],(16,8,5))
            codes=draw(agent.est,p['est'],encode(p['estmem'],hist),mask,None,64,e.reshape(16,64,2))
            if kind=='Point':return j.broadcast_to(probs(codes)[:,None,:],(16,8,5))
            return jax.lax.map(probs,codes.reshape(16,8,8,2).swapaxes(0,1)).swapaxes(0,1)
        p=weights(kind);blocks=[]
        for pos in range(0,len(x),16):
            check()
            take=np.minimum(pos+np.arange(16),len(x)-1)
            blocks.append(np.asarray(predict(p,x[take],q[take],counts[take],eps[take])))
        print(time.strftime('%FT%T'),kind,'exposure queries',flush=True)
        return np.concatenate(blocks)[:len(x)]
    prob=np.stack([measure(m) for m in ('DPT','ASTEROID','Point','Gaussian8','FM8')],axis=1)
    assert prob.shape==(len(ids),5,8,5) and np.isfinite(prob).all()
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,signature=signature,uuid=uid,device=i,dim=d,seed=s,ids=ids,first=first,
            prob=prob,actions=u,starts=starts,goals=goals,offline=offline,online=online,query=q,
            tokens=hashlib.sha256(x.tobytes()).hexdigest())
    tmp.replace(dest)
    print(time.strftime('%FT%T'),dest.name,sha(dest),flush=True)
if __name__=='__main__':main()
