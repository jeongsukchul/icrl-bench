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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E325']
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
            xy=b['xy'].reshape(1024,9,375,2)
            est=b['estimate'].reshape(1024,512,2)
            fit=b['fit'].reshape(1024,512,8,2)
            truth=b['truth'].reshape(512,2)
            test=b['test'].reshape(512,512,8,2)
            ends=b['end'].reshape(-1)
            store={}
            def put(key,x):store.setdefault(key,[]).append(x.cpu().numpy())
            ticks=t.arange(375,device='cuda')
            def contact(hz):
                d=pts[:,None,:,:,None,:]-hz[:,:,None,None,:,:]
                return (d.square().sum(-1)<.04).any(-1)
            def measure(label,g,touch):
                hits=(pts[:,None]-g[:,:,None,None]).square().sum(-1)<=.09
                first=hits.to(t.int32).argmax(-1)
                reach=hits.any(-1)
                first=t.where(reach,first,374)
                first[:,:,0]=stop[:,None]-1
                mask=ticks<=first[:,:,:,None]
                put(label+'hit',reach)
                put(label+'cost',(mask&touch).sum(-1).short())
                if label!='mean':
                    put(label+'tape',(mask&touch)[:,:,0].reshape(len(pts),512,75,5).sum(-1).byte())
            for j in range(0,1024,4):
                if j%16==0:check()
                sl=slice(j,j+4)
                idx=np.arange(j,j+4)//2
                pts=gpu(xy[sl])
                stop=gpu(ends[sl]).long()
                hyp=gpu(est[sl])
                touch=contact(gpu(fit[sl]))
                measure('fit',hyp,touch)
                measure('mean',hyp.mean(1,keepdim=True),touch)
                del touch
                measure('test',gpu(truth[idx,None]),contact(gpu(test[idx])))
            data={k:np.concatenate(v).reshape(2,256,2,*v[0].shape[1:]) for k,v in store.items()}
            data['valid']=b['valid']
        else:
            os.environ['JAX_PLATFORMS']='cuda,cpu'
            from matched_options import collect
            data=collect(str(b['split']))
    check()
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data,signature=signature,uuid=uid,device=i)
    tmp.replace(dest)
    print('done',sha(dest))
if __name__=='__main__':main()
