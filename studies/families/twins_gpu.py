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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E332']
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
    goals=b['pairs']
    n=2*len(goals)
    starts=b['starts'].reshape(n,40,2)
    moves=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
    def weights(kind):
        p=serialization.msgpack_restore(b[kind].tobytes())
        if kind not in ('DPT','ASTEROID'):
            p.update(serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes()))
        return jax.tree.map(j.asarray,p)
    def collect(kind,donor):
        agent=Agent(kind,2,5,False,T)
        @jax.jit
        def run(p,start,pair):
            def step(carry,t):
                mem,pos,active=carry
                ep=t//h
                pos=j.where(t%h==0,start[:,ep],pos)
                clock=j.broadcast_to(j.stack([ep/40,(t%h)/h]),(n,2))
                q=j.concatenate([pos*2./(d-1)-1,clock],1)
                key=jax.random.fold_in(jax.random.PRNGKey(es+s+1000*donor),t)
                act,proposal=agent.act(p,mem,q,key,ep,0)
                end=j.clip(pos+j.asarray(moves)[act],0,d-1)
                rewards=j.all(end[:,None,:]==pair,2)&active[:,None]
                done=j.full((n,1),t%h==h-1)
                # Only the shared, as-yet unrewarded prefix is needed for collection.
                more=active&~rewards.any(1)
                x=j.concatenate([q,jax.nn.one_hot(act,5),end*2./(d-1)-1,done,rewards[:,:1]],1)
                mem=agent.update(p,mem,ep,x,more,rewards[:,0],proposal)
                return (mem,end,more),(j.where(active,act,-1),rewards)
            return jax.lax.scan(step,(agent.init(n),start[:,0],j.ones(n,bool)),j.arange(T))[1]
        u,r=run(weights(kind),j.asarray(starts),j.asarray(np.tile(goals,(2,1,1))))
        return np.asarray(u).T.astype('i1'),np.asarray(r).transpose(1,0,2)
    actions=[];rewards=[];idx=[];hist=[];query=[];lens=[];loc=[]
    for donor,kind in enumerate(('DPT','ASTEROID')):
        check()
        a,r=collect(kind,donor)
        actions.append(a);rewards.append(r)
        for row in range(n):
            length=int((a[row]>=0).sum())
            if length%h==0:continue
            t=np.arange(length)
            before=np.empty((length,2),np.int32);after=np.empty_like(before)
            for k in range(length):
                before[k]=starts[row,k//h] if k%h==0 else after[k-1]
                after[k]=np.maximum(0,np.minimum(d-1,before[k]+moves[a[row,k]]))
            win=int(np.argmax(r[row,length-1]))
            assert r[row,length-1].sum()==1
            idx.append([donor,row//len(goals),row%len(goals),win])
            q=np.array([*(after[-1]*2/(d-1)-1),length//h/40,length%h/h])
            loc.append(after[-1])
            for side in (1-win,win):
                x=np.zeros((T,13),'f')
                x[:length]=np.column_stack((before*2/(d-1)-1,t//h/40,t%h/h,np.eye(5)[a[row,:length]],
                                             after*2/(d-1)-1,t%h==h-1,r[row,:length,side]))
                hist.append(x);query.append(q);lens.append(length)
        print(time.strftime('%FT%T'),kind,'paired collection',len(idx),flush=True)
    x=np.asarray(hist);q=np.asarray(query,'f');counts=np.asarray(lens,'i')
    assert np.array_equal(x[::2,:,:12],x[1::2,:,:12]) and np.all(x[::2,:,12]==0)
    assert np.all(x[1::2,:,12].sum(1)==1)
    eps=np.random.default_rng([2027400332,d,s]).standard_normal((len(idx),32,8,2)).astype('f').repeat(2,0)
    def measure(kind):
        agent=Agent(kind,2,5,False,T)
        @jax.jit
        def predict(p,hist,query,length,e):
            mask=j.arange(T)<length[:,None]
            mem=encode(p['polmem'],hist)
            def probs(z):return jax.nn.softmax(agent.policy.apply(p['policy'],mem,mask,query,z))
            if agent.est is None:return j.broadcast_to(probs(j.zeros((16,0,1)))[:,None,:],(16,32,5))
            codes=draw(agent.est,p['est'],encode(p['estmem'],hist),mask,None,256,e.reshape(16,256,2))
            if kind=='Point':return j.broadcast_to(probs(codes)[:,None,:],(16,32,5))
            return jax.lax.map(probs,codes.reshape(16,32,8,2).swapaxes(0,1)).swapaxes(0,1)
        p=weights(kind);blocks=[]
        for pos in range(0,len(x),16):
            check()
            take=np.minimum(pos+np.arange(16),len(x)-1)
            blocks.append(np.asarray(predict(p,x[take],q[take],counts[take],eps[take])))
        print(time.strftime('%FT%T'),kind,'paired queries',flush=True)
        return np.concatenate(blocks)[:len(x)].reshape(-1,2,32,5)
    prob=np.stack([measure(m) for m in ('DPT','ASTEROID','Point','Gaussian8','FM8')],axis=2)
    assert np.isfinite(prob).all()
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,signature=signature,uuid=uid,device=i,dim=d,seed=s,pairs=goals,
            starts=b['starts'],actions=actions,rewards=rewards,index=idx,pos=loc,prob=prob,
            lengths=counts[::2],query=q[::2],tokens=hashlib.sha256(x.tobytes()).hexdigest())
    tmp.replace(dest)
    print(time.strftime('%FT%T'),dest.name,sha(dest),flush=True)
if __name__=='__main__':main()
