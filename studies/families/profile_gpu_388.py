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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E388']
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
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    import torch
    assert torch.cuda.device_count()==1
    name=torch.cuda.get_device_name(0)
    assert ('A6000' in name if rem else 'V100' in name)
    print(time.strftime('%FT%T'),name,i,uid,'PID',os.getpid(),bank.name,flush=True)
    seed=int(dest.stem.split('-')[1])
    assert rem==(seed>=94)
    def exclusive():
        check()
        if any(int(p)!=os.getpid() for p in get('-i',uid,'--query-compute-apps=pid').splitlines()):raise SystemExit(75)
    torch.empty(1,device='cuda')
    exclusive()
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
    out.update(device=i)
    if bank.name=='fit.npz':
        train(bank,dest,seed,out,Shared,tensor,inputs,exclusive)
    else:
        evaluate(bank,dest,seed,out,Shared,tensor,inputs,exclusive)
    exclusive()
    out['seconds']=time.monotonic()-start
    save(dest,out)
    print('complete',seed,sha(dest),flush=True)

def save(path,data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as h:np.savez_compressed(h,**data)
    tmp.replace(path)

def evaluate(bank,dest,seed,out,Shared,tensor,inputs,check):
    import torch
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
        source=dest.with_name(f'E388-{seed}-fit.npz')
        assert sha(source)==b[f'train{seed}']
        out['fit_sha']=sha(source)
        with np.load(source) as f:
            models={}
            out['median_sd']=f['median_sd']
            for m in ('FixedUnit','FixedMedian','RandomKeep','SeenOnly',*PROFILES,'Point','Gaussian','FM','Joint','Forward'):
                net=Shared()
                net.load_state_dict({k:torch.from_numpy(f[m+'_'+k]) for k in net.state_dict()})
                models[m]=net.to('cuda').eval().requires_grad_(False)
    def cpu(v):return v.detach().cpu().numpy()
    rng=torch.Generator(device='cuda').manual_seed(388000+seed)
    noise=torch.randn(len(q),32,device='cuda',generator=rng)
    signs=2*torch.randint(2,noise.shape,device='cuda',generator=rng)-1
    out['noise']=cpu(noise)
    out['signs']=cpu(signs)
    z0=torch.zeros_like(q[:,:1])
    out['Point_samples']=cpu(models['Point'](q,z0,y,z0+1,z0,z0,'fm').clamp(-1,1))
    mu,logsd=models['Gaussian'](q,z0,y,z0+1,z0,z0,'gauss').chunk(2,-1)
    out['mu']=cpu(mu)
    out['sd']=cpu(logsd.clamp(-4,1).exp())
    out['Gaussian_samples']=cpu((mu+noise*logsd.clamp(-4,1).exp()).clamp(-1,1))
    for m in ('FixedUnit','FixedMedian','RandomKeep','SeenOnly',*PROFILES):
        out[m+'_samples']=cpu(models[m](q,z0,y,z0+1,z0,z0,'gauss')[:,:1].clamp(-1,1))
    for method,forward in [('FM','Forward'),('Joint','Joint')]:
        pieces={}
        for start in range(0,len(q),128):
            check()
            sl=slice(start,start+128)
            x=q[sl].repeat_interleave(32,0)
            h=y[sl].repeat_interleave(32,0)
            z=noise[sl].reshape(-1,1)
            a=torch.zeros_like(z)
            for j in range(16):
                z=z+models[method](x,a,h,a+1,z,a+j/16,'fm')/16
            z=z.clamp(-1,1).requires_grad_()
            pred=models[forward](x,a,h,a,z,a,'dyn')
            grad=torch.autograd.grad(((pred-h[:,:4])**2).sum(),z)[0]
            delta=.1*grad
            tmp={method:z, method+'_grad':grad}
            if method=='FM':tmp['Separate']=z-delta
            else:tmp.update(Guided=z-delta,Reverse=z+delta,Random=z+signs[sl].reshape(-1,1)*delta.abs())
            for k,v in tmp.items():
                pieces.setdefault(k,[]).append(cpu(v if k.endswith('_grad') else v.clamp(-1,1)).reshape(-1,32))
        for k,v in pieces.items():out[k if k.endswith('_grad') else k+'_samples']=np.concatenate(v)

PROFILES=('GlobalProfile','FailureProfile','VisibilityProfile')

def group_ids(method,failed,visible):
    if method=='GlobalProfile':return visible*0
    if method=='VisibilityProfile':return visible
    if method=='FailureProfile':return failed+visible
    raise ValueError(method)

def profile_loss(prediction,target,groups):
    """Use the bounded Gaussian MLE variance of each group, without differentiating the fitted scales."""
    import torch
    sq=(prediction-target).square().flatten()
    group=groups.reshape(-1,1)
    masks=(group==torch.arange(3,device=group.device)).to(sq.dtype)
    raw=(masks*sq.detach()[:,None]).sum(0)/masks.sum(0).clamp_min(1)
    scale=raw.clamp(float(np.exp(-8)),float(np.exp(2)))
    var=(masks*scale).sum(1)
    return .5*(var.log()+sq/var).mean(),sq.detach(),scale

def train(bank,dest,seed,out,Shared,tensor,inputs,check):
    import torch
    with np.load(bank) as b:
        q,y=inputs(b['q'],b['y'])
        z=tensor(b['z'])[:,None]
        failed=tensor(b['failed']).bool()
    rng=torch.Generator(device='cuda').manual_seed(306000+seed)
    batch=torch.randint(len(q),(1200,128),device='cuda',generator=rng)
    flags=torch.randint(2,batch.shape,device='cuda',generator=rng).bool()
    out.update(batches=batch.cpu().numpy(),flags=flags.cpu().numpy())
    with np.load(bank) as b:
        key=str(seed)+'_'
        for k in ('batches','flags'):
            np.testing.assert_array_equal(out[k],b[key+k])
        assert str(torch.__version__)==str(b[key+'torch_version'])
        for k in b.files:
            if k.startswith(key) and k[len(key):].startswith(('RandomKeep_','SeenOnly_','FixedUnit_','FixedMedian_','Gaussian_','Point_','FM_','Joint_','Forward_')):
                out[k[len(key):]]=b[k]
        out['median_sd']=b[key+'median_sd']
    for m in PROFILES:
        groups=group_ids(m,failed[batch].long(),(flags & failed[batch]).long())
        check()
        path=bank.parent/(dest.stem+'-'+m+'.npz')
        if not path.exists():
            torch.manual_seed(seed)
            net=Shared().to('cuda')
            opt=torch.optim.AdamW(net.parameters(),lr=.001)
            stats=[]
            squared=[]
            fitted=[]
            for u,w in enumerate(batch):
                if u%100==0:check()
                x,h,target=q[w],y[w],z[w]
                a=torch.zeros_like(target)
                seen=(flags[u]&failed[w])[:,None].float()
                mu=net(x,a,h,seen,a,a,'gauss')[:,:1]
                loss,sq,profile=profile_loss(mu,target,groups[u])
                squared.append(sq)
                fitted.append(profile)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if (u+1)%50==0:stats.append([u+1,loss.item()])
            assert np.isfinite(stats).all()
            save(path,dict(signature=out['signature'],seed=seed,method=m,logs=stats,
                           squared=torch.stack(squared).cpu().numpy(),variances=torch.stack(fitted).cpu().numpy(),
                           **{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}))
            print(time.strftime('%FT%T'),m,stats[-1],flush=True)
        with np.load(path) as b:
            assert b['signature']==out['signature'] and b['seed']==seed and b['method']==m
            out.update({m+'_'+k:b[k] for k in b.files if k not in ('signature','seed','method')})

if __name__=='__main__':main()
