"""FP64 paired area integration. One locked GPU per process. No model inputs."""
from pathlib import Path
import hashlib,sys,subprocess as sub,fcntl,os,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clouds(seed):
    r=np.random.RandomState(int(seed)+1000000)
    for _ in range(4):
        theta=r.uniform(-np.pi,np.pi,65536)
        radius=np.sqrt(r.uniform(0,.195**2,65536))
        yield np.stack([radius*np.cos(theta),radius*np.sin(theta)],1)
def compute(torch,x,where,paths):
    def inside(a,b):
        diff=a[:,None,:]-b[None,:,:]
        return diff.square_().sum(2).amin(1)<.0025
    ring=x.square().sum(1)>=.15**2
    if where is not None:
        prior=inside(x,where[:-1]) if len(where)>1 else torch.zeros_like(ring)
        ok=(~prior & inside(x,where[-1:]))[:,None]
    else:
        # 16 paths of 50 steps. Block calculation caps temporary device memory.
        ok=torch.cat([((x[:,None,None,:]-chunk[None,:,:,:]).square_().sum(3).amin(2)<.0025)
                      for chunk in paths.split(4)],1)
    return torch.stack([ok.sum(0), (ok & ring[:,None]).sum(0)]),ring.sum()
def integrate(torch,d,i):
    nums=torch.zeros((2,2,34),device='cuda',dtype=torch.int64)
    den=torch.zeros(4,device='cuda',dtype=torch.int64)
    for k,cloud in enumerate(clouds(d['seed'][i])):
        x=torch.as_tensor(cloud,device='cuda')
        den[k]=(x.square().sum(1)>=.15**2).sum()
        for j,(a,b) in enumerate(d['when'][i]):
            if b>250:continue
            if k<2:
                part=d['prefix'][i,j,:a] if k==0 else d['prefix'][i,j,a:b]
                pos=torch.as_tensor(part,device='cuda')
                got,_=compute(torch,x,pos,None)
            else:
                paths=torch.as_tensor(d['paths'][i,j],device='cuda')
                got,_=compute(torch,x,None,paths)
            start,end=[(0,1),(1,2),(2,18),(18,34)][k]
            nums[j,:,start:end]=got
    return nums.cpu().numpy(),den.cpu().numpy()
def main():
    bank,dest,signature,target=sys.argv[1:]
    bank=Path(bank);dest=Path(dest)
    assert sha(bank)==signature and target in ('a6000','v100')
    home=Path.home()
    rem=target=='a6000'
    repo=Path(__file__).resolve().parents[2]
    b=Path('runs/track_a_1215/families_1218')
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E310']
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
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    import torch
    assert torch.cuda.device_count()==1
    name=torch.cuda.get_device_name(0)
    assert ('A6000' in name if rem else 'V100' in name)
    print(time.strftime('%FT%T'),name,i,uid,'PID',os.getpid(),bank.name,flush=True)
    with np.load(bank) as z:d={key:z[key] for key in ('seed','prefix','paths','when')}
    results=[]
    for j in range(len(d['seed'])):
        check()
        results.append(integrate(torch,d,j))
        if j%24==23:print(bank.name,j+1,flush=True)
    tmp=dest.with_suffix('.tmp')
    counts,dens=map(np.stack,zip(*results))
    with tmp.open('wb') as f:np.savez(f,counts=counts,dens=dens,signature=signature,name=name,uid=uid,idx=i,version=str(torch.__version__))
    tmp.replace(dest)
    print('done',sha(dest),flush=True)
if __name__=='__main__':main()
