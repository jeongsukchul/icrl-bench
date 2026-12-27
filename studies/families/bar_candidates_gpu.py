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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E366']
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
    import torch
    assert torch.cuda.device_count()==1
    name=torch.cuda.get_device_name(0)
    assert ('A6000' in name if rem else 'V100' in name)
    print(time.strftime('%FT%T'),name,i,uid,'PID',os.getpid(),bank.name,flush=True)
    seed=int(dest.stem.split('-')[1])
    assert rem==(seed>=94)
    from torch import nn
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    class Shared(nn.Module):
        def __init__(self,d=1):
            super().__init__()
            self.project=nn.Linear(11+d+56,64)
            block=nn.TransformerEncoderLayer(64,4,128,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
            self.enc=nn.TransformerEncoder(block,2,norm=nn.LayerNorm(64),enable_nested_tensor=False)
            self.flow=nn.Linear(64,d)
            self.outcome=nn.Linear(64,4)
            self.action=nn.Linear(64,13)
            self.gauss=nn.Linear(64,2)
            self.register_buffer('mask',torch.tensor([[False,True],[False,False]]))
        def forward(self,q,a,y,seen,z,t,mode):
            # prior trial token, followed by a query. Dynamics cannot see y.
            zero=torch.zeros_like(t)
            if mode=='dyn':
                h=torch.cat([q,a,torch.zeros_like(y),zero,torch.zeros_like(z),zero,zero],1)
            else:
                h=torch.cat([q,a*seen,y*seen,seen,torch.zeros_like(z),zero,zero],1)
            flag=torch.full_like(t,2. if mode=='dyn' else 1.)
            query=torch.cat([q,zero,torch.zeros_like(y),zero,z,t,flag],1)
            x=self.enc(self.project(torch.stack([h,query],1)),mask=self.mask)[:,1]
            return {'gauss':self.gauss,'dyn':self.outcome,'fm':self.flow,'act':self.action}[mode](x)

    def tensor(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
    def inputs(q,y):
        return (tensor(q)-tensor([0,.65,0]))/tensor([.1,.05,.1]), tensor(y)/tensor([.2,.2,1,1]+[1]*56)
    start=time.monotonic()
    out=dict(seed=seed,name=name,uuid=uid,signature=signature,torch_version=str(torch.__version__))
    with torch.no_grad(),np.load(bank) as b:
        q,y=inputs(b['evalq'],b['evaly'])
        rq,ry=inputs(b['refq'],b['refy'])
        for m in b['methods'].tolist():
            check()
            key=f'{seed}_{m}_'
            model=Shared()
            model.load_state_dict({k:torch.from_numpy(b[key+k]) for k in model.state_dict()},strict=True)
            model.to('cuda').eval()
            def predict(x,history):
                x=x*0 if 'Mask' in m else x
                kept=60 if m.endswith('Cmd') else 6 if m.endswith('Time') else 4
                h=history.clone()
                h[:,kept:]=0
                zero=torch.zeros_like(x[:,:1])
                return model(x,zero,h,zero+1,zero,zero,'act').cpu().numpy()
            ref=predict(rq,ry)
            np.testing.assert_allclose(ref,b[key+'ref'],atol=1e-4,rtol=1e-5)
            np.testing.assert_array_equal(ref.argmax(1),b[key+'ref'].argmax(1))
            out[m+'_ref']=ref
            out[m+'_logits']=predict(q,y)
        def design(q,y,e,c):
            e=e.astype(float);c=c.astype(float)
            f=.6*e+.4*c
            a,b2=np.argsort(-f,kind='stable')[:,:2].T
            i=np.arange(len(a));d=b2-a
            def gap(x):return x[i,a]-x[i,b2]
            base=np.c_[np.ones(len(d)),a,b2,d,abs(d),gap(e),gap(c),gap(f),f[i,a],(a-6)*d]
            return np.c_[base,d[:,None]*q,d[:,None]*y],a,b2
        train=[];labels=[]
        for j in (363,364):
            x,a,b2=design(b[f'q{j}'],b[f'y{j}'],b[f'{seed}_DPTMask_{j}'],b[f'{seed}_DPTMaskCmd_{j}'])
            h=b[f'h{j}'];i=np.arange(len(h));active=~h[:,6]
            train.append(x[active]);labels.append((h[i,b2].astype(float)-h[i,a])[active])
        x0=np.vstack(train)
        target=torch.as_tensor(np.concatenate(labels),device='cuda',dtype=torch.float64)
        x1,a,b2=design(b['evalq'],b['evaly'],out['DPTMask_logits'],out['DPTMaskCmd_logits'])
        for m,cols in dict(Rank=np.arange(10),End=np.arange(17),Full=np.arange(73),Blind=np.r_[0:10,13:73]).items():
            check()
            x=x0[:,cols];mu=x.mean(0);sd=x.std(0).clip(.001);mu[0]=0;sd[0]=1
            X=torch.as_tensor((x-mu)/sd,dtype=torch.float64,device='cuda')
            # Positive definite system. Cholesky avoids LU's CUDA synchronization path.
            L=torch.linalg.cholesky(X.T@X+10*torch.eye(len(cols),device='cuda',dtype=X.dtype))
            beta=torch.cholesky_solve((X.T@target)[:,None],L).ravel()
            out[m+'_mse']=float(((X@beta-target)**2).mean())
            out[m+'_coef']=np.stack([mu,sd,beta.cpu().numpy()])
            out[m+'_gain']=((x1[:,cols]-mu)/sd)@out[m+'_coef'][2]
            out[m+'_n']=len(x)
            assert np.isfinite(out[m+'_gain']).all()
    out['seconds']=time.monotonic()-start
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as h:np.savez_compressed(h,**out)
    tmp.replace(dest)
    print('complete',seed,sha(dest),flush=True)
if __name__=='__main__':main()
