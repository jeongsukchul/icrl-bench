from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from axis_rules import KINDS,N

def parse_pilot(text):
    import re
    hashes=re.findall(r"^E369_PROOF=([0-9a-f]{64})$",text,re.M)
    if len(hashes)!=1:raise ValueError("missing or repeated pilot hash")
    return hashes[0]

def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2] if not rem else home
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E369']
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
            for _ in range(3):
                time.sleep(1)
                if idle(i)!=uid:break
            else:break
        except BlockingIOError:pass
        for h in handles:h.close()
    else:raise SystemExit(75)
    check()
    if idle(i)!=uid:raise SystemExit(75)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    print(time.strftime('%FT%T'),target,i,uid,'PID',os.getpid(),bank.name,flush=True)
    os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_SKIP_CUDA_CONSTRAINTS_CHECK='1')
    os.environ.update(XLA_FLAGS='--xla_gpu_autotune_level=0',JAX_ENABLE_COMPILATION_CACHE='false')
    # The parent retains device and output locks during the separate pilot.
    pilot=parse_pilot(sub.check_output([sys.executable,'-Bu',__file__,'pilot',str(bank)],text=True))
    check()
    # A finished CUDA pilot can leave a nonzero trailing sample in nvidia-smi.
    print('post-pilot', get('-i',uid,'--query-gpu=memory.used,utilization.gpu'),flush=True)
    time.sleep(1.5)
    check()
    if idle(i)!=uid:raise SystemExit(75)
    execute(bank,dest,signature,target,uid,i,pilot,check)

def execute(bank,dest=None,signature=None,target=None,uid=None,i=None,pilot=None,check=lambda:None):
    import jax
    import jax.numpy as j
    from flax import serialization
    from jax.experimental.serialize_executable import serialize
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    with np.load(bank) as a:b=dict(a)
    d,s=int(b['dim']),int(b['seed'])
    for name,k in [('prefix_model','modelcode'),('axis_rules','helper')]:
        assert sha(Path(__file__).with_name(name+'.py'))==b[k]
    def run(kind,seed,save):
        params=serialization.msgpack_restore(b[kind].tobytes())
        if kind in KINDS[2:]:
            extra=serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes())
            assert set(extra)=={'est','estmem'}
            params.update(extra)
        args=(jax.tree.map(j.asarray,params),b['pos'],b['act'],b['swap_pos'],b['swap_act'],seed)
        exe=build(d,kind).lower(*args).compile()
        version=''
        if save:
            binary=serialize(exe)[0]
            version=hashlib.sha256(binary).hexdigest()
            f=bank.parent/(bank.stem+'-'+kind+'-'+version+'.xla')
            if not f.exists():f.write_bytes(binary)
            assert sha(f)==version
        return np.asarray(exe(*args)),version

    result,_=run('FM8',int(b['eval_seed'])+90000,False)
    proof=hashlib.sha256(result.tobytes()).hexdigest()
    if dest is None:
        print("E369_PROOF="+proof)
        return
    assert pilot==proof
    print('pilot',proof,flush=True)
    for m in KINDS:
        check()
        f=dest.parent/(dest.name+'-'+m+'.npz')
        if f.exists():
            with np.load(f) as z:assert z['signature']==signature and z['method']==m and z['proof']==proof
            continue
        logits,version=run(m,int(b['eval_seed']),True)
        assert logits.shape==(2,N,3,5) and np.isfinite(logits).all()
        tmp=f.with_suffix('.tmp')
        with tmp.open('wb') as fh:
            np.savez_compressed(fh,signature=signature,uuid=uid,target=target,device=i,method=m,dim=d,seed=s,
                eval_seed=b['eval_seed'],logits=logits,proof=proof,compiled=version)
        tmp.replace(f)
        print(time.strftime('%FT%T'),m,sha(f),flush=True)

def build(d,kind):
    import jax
    import jax.numpy as j
    from prefix_model import Agent,draw,encode
    agent=Agent(kind,2,5,False,d*10)
    def one(p,pos,act,key):
        t=d*5
        x=pos.reshape(2*N,t+1,2)*2./(d-1)-1
        clock=j.broadcast_to(j.arange(t)/(d*10),(2*N,t))
        zero=j.zeros_like(clock)
        tokens=j.concatenate([x[:,:-1],zero[...,None],clock[...,None],jax.nn.one_hot(act.reshape(2*N,t),5),
                              x[:,1:],zero[...,None],zero[...,None]],-1)
        valid=j.ones_like(clock,dtype=bool)
        est=encode(p['estmem'],tokens) if agent.est else tokens[:,:,:0]
        mem=encode(p['polmem'],tokens)
        query=j.concatenate([x[:,-1],j.broadcast_to(j.array([0.,.5]),(2*N,2))],1)
        eps=jax.random.normal(key,(2*N,agent.count,2))
        z=draw(agent.est,p.get('est'),est,valid,key,agent.count,eps)
        return agent.policy.apply(p['policy'],mem,valid,query,z)
    @jax.jit
    def evaluate(p,pos,act,swap_pos,swap_act,seed):
        k1,k2=jax.random.split(jax.random.PRNGKey(seed))
        a=one(p,pos,act,k1)
        b=one(p,pos,act,k2) if kind in ('Gaussian8','FM8') else a
        c=one(p,swap_pos,swap_act,k2)
        return j.stack([a,b,c],axis=1).reshape(2,N,3,5)
    return evaluate
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-') and os.environ['XLA_FLAGS']=='--xla_gpu_autotune_level=0'
        execute(Path(sys.argv[2]))
    else:main()
