from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from location_rules import KINDS,arms,MOVES

def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E351']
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
    assert sha(Path(__file__).with_name('location_rules.py'))==b['helper']
    make,goals,n,idx=build(b,d)
    for kind in KINDS:
        check()
        params=jax.tree.map(j.asarray,serialization.msgpack_restore(b[kind].tobytes()))
        if kind not in KINDS[:2]:
            frozen=serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes())
            assert set(frozen)=={'est','estmem'}
            params.update(jax.tree.map(j.asarray,frozen))
        run=make(kind)
        for arm in arms(kind):
            check()
            method=kind+arm
            f=dest.parent/(dest.name+'-'+method+'.npz')
            if f.exists():
                with np.load(f) as a:assert a['signature']==signature and a['method']==method
                continue
            direct=idx if arm in ('Read','Both') else j.arange(n)
            latent=idx if arm in ('Z','Both') else j.arange(n)
            act,r,pr,z=run(params,direct,latent)
            def shaped(x):
                return np.asarray(x).reshape(2,len(b['world']),16,2,*x.shape[1:])
            tmp=f.with_suffix('.tmp')
            with tmp.open('wb') as fh:
                np.savez_compressed(fh,signature=signature,uuid=uid,target=target,device=i,method=method,dim=d,seed=s,
                    eval_seed=b['eval_seed'],world=b['world'],starts=b['starts'],paths=b['paths'],
                    actions=shaped(act).astype('u1'),reward=shaped(r),prob=shaped(pr),z=shaped(z))
            tmp.replace(f)
            print(time.strftime('%FT%T'),method,sha(f),flush=True)

def build(b,d):
    import jax
    import jax.numpy as j
    from prefix_model import Agent,encode,draw
    H=d*10
    pairs=len(b['world'])
    streams=pairs*16
    n=4*streams
    # split x pair x trajectory x goal, goal is the fastest varying dimension.
    goals=j.asarray(np.tile(np.repeat(b['world'],16,axis=0).reshape(-1,2),(2,1)))
    starts=j.asarray(np.repeat(b['starts'].reshape(-1,2),32,axis=0))
    prefix=j.asarray(np.tile(np.repeat(b['paths'].reshape(-1,H),2,axis=0),(2,1)))
    idx=j.arange(n)^1
    def shared(x):
        return j.tile(j.repeat(x,2,axis=0),(2,)+(1,)*(x.ndim-1))
    key=jax.random.PRNGKey(int(b['eval_seed']))
    @jax.jit
    def history():
        def step(pos,t):
            a=prefix[:,t]
            end=j.clip(pos+j.asarray(MOVES)[a],0,d-1)
            clock=j.broadcast_to(j.stack([0.,t/H]),(n,2))
            tok=j.concatenate([pos*2./(d-1)-1,clock,jax.nn.one_hot(a,5),end*2./(d-1)-1,
                j.full((n,1),t==H-1),j.all(end==goals,1,keepdims=True)],1)
            return end,tok
        return jax.lax.scan(step,j.zeros_like(goals),j.arange(H))[1].swapaxes(0,1)
    tokens=history()
    assert np.all(np.asarray(tokens[:,:,-1]).sum(1)==1)
    def make(kind):
        agent=Agent(kind,2,5,False,2*H)
        @jax.jit
        def run(p,direct,latent):
            def enc(tok):
                x=encode(p['polmem'],tok)
                if agent.est:x=j.concatenate([x,encode(p['estmem'],tok)],-1)
                return x
            first=enc(tokens)
            mem=j.concatenate([first[direct,:,:32],first[latent,:,32:]],-1)
            mem=j.pad(mem,((0,0),(0,H),(0,0)))
            def body(c,t):
                h,pos=c
                timecode=j.broadcast_to(j.stack([1/40,t/H]),(n,2))
                q=j.concatenate((pos*2./(d-1)-1,timecode),1)
                mask=j.broadcast_to(j.arange(2*H)<H+t,(n,2*H))
                rk,ak=jax.random.split(jax.random.fold_in(key,t))
                noise=shared(jax.random.normal(rk,(streams,agent.count,2)))
                z=draw(agent.est,p.get('est'),h[:,:,32:],mask,rk,agent.count,noise)
                l=agent.policy.apply(p['policy'],h[:,:,:32],mask,q,z)
                act=j.argmax(l+shared(jax.random.gumbel(ak,(streams,5))),-1)
                end=j.clip(pos+j.asarray(MOVES)[act],0,d-1)
                reward=j.all(end==goals,1)
                x=j.concatenate([q,jax.nn.one_hot(act,5),end*2./(d-1)-1,j.full((n,1),t==H-1),reward[:,None]],1)
                return (h.at[:,H+t].set(enc(x)),end),(act,reward,jax.nn.softmax(l),z)
            _,(a,r,pr,z)=jax.lax.scan(body,(mem,starts),j.arange(H))
            return a.T,r.T,pr[0],z[0]
        return run
    return make,goals,n,idx
if __name__=='__main__':main()
