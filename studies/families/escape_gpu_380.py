from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
from escape_rules_380 import KINDS,ARMS,MOVES

def parse_pilot(text):
    import re
    hashes=re.findall(r"^E380_PROOF=([0-9a-f]{64})$",text,re.M)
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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E380']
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
    def exclusive():
        check()
        pids=get('-i',uid,'--query-compute-apps=pid').splitlines()
        if any(int(pid)!=os.getpid() for pid in pids):
            print('competing GPU process, yielding own job',pids,flush=True)
            raise SystemExit(75)
    # The parent retains device and output locks during the separate pilot.
    pilot=parse_pilot(sub.check_output([sys.executable,'-Bu',__file__,'pilot',str(bank)],text=True))
    check()
    # A finished CUDA pilot can leave a nonzero trailing sample in nvidia-smi.
    print('post-pilot', get('-i',uid,'--query-gpu=memory.used,utilization.gpu'),flush=True)
    time.sleep(1.5)
    check()
    if idle(i)!=uid:raise SystemExit(75)
    execute(bank,dest,signature,target,uid,i,pilot,exclusive)

def execute(bank,dest=None,signature=None,target=None,uid=None,i=None,pilot=None,check=lambda:None):
    import jax
    import jax.numpy as j
    from flax import serialization
    from jax.experimental.serialize_executable import serialize
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    with np.load(bank) as a:b=dict(a)
    d,s=int(b['dim']),int(b['seed'])
    for name,k in [('prefix_model','modelcode'),('escape_rules_380','helper')]:
        assert sha(Path(__file__).with_name(name+'.py'))==b[k]
    runs={}
    def run(kind,mode,sl,seed):
        if kind not in runs:
            params={} if kind=='Uniform' else serialization.msgpack_restore(b[kind].tobytes())
            if kind in KINDS[2:]:
                extra=serialization.msgpack_restore(b['Fit'+kind.rstrip('8')].tobytes())
                assert set(extra)=={'est','estmem'}
                params.update(extra)
            params=jax.tree.map(j.asarray,params)
            exe=build(b,d,kind).lower(params,mode,b['starts'][:,:,sl],seed).compile()
            binary=serialize(exe)[0]
            version=hashlib.sha256(binary).hexdigest()
            if dest is not None:
                f=bank.parent/(bank.stem+'-'+kind+'-'+version+'.xla')
                if not f.exists():f.write_bytes(binary)
                assert sha(f)==version
                print('compiled',kind,version,jax.__version__,flush=True)
            runs[kind]=(exe,params,version)
        exe,params,_=runs[kind]
        return tuple(np.asarray(v) for v in exe(params,mode,b['starts'][:,:,sl],seed))
    result=run('FM8',1,slice(0,16),int(b['eval_seed'])+90000)
    proof=hashlib.sha256(b''.join(x.tobytes() for x in result)).hexdigest()
    if dest is None:
        print("E380_PROOF="+proof)
        return
    print('pilot',pilot,proof,flush=True)
    assert pilot==proof
    for m,(kind,mode) in ARMS.items():
        check()
        f=dest.parent/(dest.name+'-'+m+'.npz')
        if f.exists():
            with np.load(f) as z:assert z['signature']==signature and z['method']==m and z['proof']==proof
            continue
        parts=[]
        for block in range(2):
            check()
            sl=slice(16*block,16*(block+1))
            chunk=run(kind,mode,sl,int(b['eval_seed'])+10000*block)
            check()
            parts.append([v.reshape(2,len(b['world']),16,*v.shape[1:]) for v in chunk])
        a,r,candidates,index,raw=[np.concatenate(v,axis=2) for v in zip(*parts)]
        tmp=f.with_suffix('.tmp')
        with tmp.open('wb') as fh:
            np.savez_compressed(fh,signature=signature,uuid=uid,target=target,device=i,method=m,dim=d,seed=s,
                eval_seed=b['eval_seed'],world=b['world'],starts=b['starts'],actions=a.astype('u1'),reward=r,
                proof=proof,candidates=candidates,index=index,raw=raw,compiled=runs[kind][2])
        tmp.replace(f)
        print(time.strftime('%FT%T'),m,sha(f),flush=True)

def build(b,d,kind):
    import jax
    import jax.numpy as j
    from prefix_model import Agent,draw
    H=d*10
    goals=j.asarray(np.broadcast_to(b['world'][None,:,None,:],(2,len(b['world']),16,2)).reshape(-1,2))
    n=len(goals)
    agent=None if kind=='Uniform' else Agent(kind,2,5,False,H)
    @jax.jit
    def run(p,mode,initial,seed):
        key=jax.random.PRNGKey(seed)
        def body(c,t):
            st,pos,previous,seen,found=c
            clock=j.broadcast_to(j.stack([0.,t/H]),(n,2))
            q=j.concatenate((pos*2./(d-1)-1,clock),1)
            ek,ak=jax.random.split(jax.random.fold_in(key,t))
            if agent is None:
                logits=j.zeros((n,5))
            else:
                mem,num=st[:2]
                mask=j.arange(H)[None]<num[:,None]
                eps=jax.random.normal(ek,(n,agent.count,2))
                z=draw(agent.est,p.get('est'),mem[:,:,32:],mask,ek,agent.count,eps)
                logits=agent.policy.apply(p['policy'],mem[:,:,:32],mask,q,z)
            raw=jax.random.categorical(ak,logits,shape=(8,n)).T
            actions=raw
            xy=j.clip(pos[:,None,:]+j.asarray(MOVES)[actions],0,d-1)
            move=j.any(xy!=pos[:,None,:],axis=-1)
            local=move&j.any(xy!=previous[:,None,:],axis=-1)
            old=j.take_along_axis(seen,xy[:,:,0]*d+xy[:,:,1],axis=1)
            rank=move.astype(j.int32)+local.astype(j.int32)+(local&~old).astype(j.int32)
            # Look at all legal neighbors, independently of proposal availability.
            adj=j.clip(pos[:,None,:]+j.asarray(MOVES[:4]),0,d-1)
            visited=j.take_along_axis(seen,adj[:,:,0]*d+adj[:,:,1],axis=1)
            trapped=j.all(visited|j.all(adj==pos[:,None,:],axis=-1),axis=1)
            nxt=j.clip(xy[:,:,None,:]+j.asarray(MOVES[:4]),0,d-1)
            old2=seen[j.arange(n)[:,None,None],nxt[...,0]*d+nxt[...,1]]
            escape=local&j.any(~old2,axis=2)&trapped[:,None]&(t<H-1)&(mode==1)
            ix=j.argmax(rank+escape.astype(j.int32)*4,axis=1)
            ix=j.where(found,0,ix)
            a=j.where(found,4,actions[j.arange(n),ix])
            end=j.clip(pos+j.asarray(MOVES)[a],0,d-1)
            ix=j.where(found,8,ix)
            r=j.all(end==goals,1)
            seen=seen.at[j.arange(n),end[:,0]*d+end[:,1]].set(~r)
            token=j.concatenate([q,jax.nn.one_hot(a,5),end*2./(d-1)-1,j.full((n,1),t==H-1),r[:,None]],1)
            new=() if agent is None else agent.update(p,st,0,token,j.ones(n,bool),r,(eps,z))
            return (new,end,pos,seen,found|r),(a,r,actions.astype(j.uint8),ix.astype(j.uint8),raw.astype(j.uint8))
        init=(() if agent is None else agent.init(n),initial.reshape(-1,2),initial.reshape(-1,2),j.zeros((n,d*d),bool),j.zeros(n,bool))
        _,result=jax.lax.scan(body,init,j.arange(H))
        return tuple(j.swapaxes(x,0,1) for x in result)
    return run
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-') and os.environ['XLA_FLAGS']=='--xla_gpu_autotune_level=0'
        execute(Path(sys.argv[2]))
    else:main()
