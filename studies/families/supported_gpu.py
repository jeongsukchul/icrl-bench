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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E327']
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
    with np.load(bank) as b:
        if rem:
            import torch as t
            assert t.cuda.device_count()==1 and 'A6000' in t.cuda.get_device_name(0)
            def gpu(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
            store={}
            ticks=t.arange(375,device='cuda')
            def put(k,a):
                store.setdefault(k,[]).append(a.cpu().numpy())
            xy,est,fit,end=[b[k] for k in ('xy','estimate','fit','end')]
            for start in range(0,len(xy),4):
                check()
                sl=slice(start,start+4)
                pts=gpu(xy[sl])
                goals=gpu(est[sl])
                hz=gpu(fit[sl])
                dist=pts[:,None,:,:,None,:]-hz[:,:,None,None,:,:]
                touch=(dist.square().sum(-1)<.04).any(-1)
                del dist
                avg=goals.mean(1,keepdim=True)
                idx=(goals-avg).square().sum(-1).argmin(1)
                put('idx',idx)
                rep=goals[t.arange(len(pts),device='cuda'),idx][:,None]
                for name,target_goal in [('fit',goals),('mean',avg),('rep',rep)]:
                    hit=(pts[:,None]-target_goal[:,:,None,None]).square().sum(-1)<=.09
                    first=hit.int().argmax(-1)
                    reach=hit.any(-1)
                    first=t.where(reach,first,374)
                    first[:,:,0]=gpu(end[sl]).long()[:,None]-1
                    cost=(ticks<=first[...,None])&touch
                    put(name+'hit',reach)
                    put(name+'cost',cost.sum(-1).short())
                    if name=='fit':
                        put('fittape',cost[:,:,0].reshape(len(pts),512,75,5).sum(-1).byte())
            data={k:np.concatenate(v) for k,v in store.items()}
        else:
            os.environ['JAX_PLATFORMS']='cuda,cpu'
            from supported_goal import predict
            data=predict(b)
    check()
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data,signature=signature,uuid=uid,device=i)
    tmp.replace(dest)
    print('done',sha(dest))
if __name__=='__main__':main()
