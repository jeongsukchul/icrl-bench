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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E319']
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
    assert rem==(seed>=87)
    from torch import nn
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    class Shared(nn.Module):
        def __init__(self,d=1):
            super().__init__()
            self.project=nn.Linear(11+d,64)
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
        return (tensor(q)-tensor([0,.65,0]))/tensor([.1,.05,.1]), tensor(y)/tensor([.2,.2,1,1])
    start=time.monotonic()
    out=dict(seed=seed,name=name,uuid=uid,signature=signature,torch_version=str(torch.__version__))
    fit='fit' in dest.stem
    def selector():
        torch.manual_seed(seed)
        return nn.Sequential(nn.Linear(3,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,13)).cuda()
    with torch.no_grad(),np.load(bank) as b:
        q,y=inputs(b['evalq'],b['evaly'])
        grid=tensor(b['grid'])
        zero=torch.zeros_like(q[:,:1])
        for e in ((317,) if fit else (316,317)):
            rq,ry=inputs(b[f'q{e}'],b[f'y{e}'])
            for m in (('DPT','ASTEROID') if e==316 else b['methods'].tolist()):
                check()
                key=f'{e}_{seed}_{m}_'
                model=Shared()
                model.load_state_dict({k:torch.from_numpy(b[key+k]) for k in model.state_dict()},strict=True)
                model.to('cuda').eval()
                masked=m not in ('DPT','ASTEROID')
                x=q*0 if masked else q
                rz=torch.zeros_like(rq[:,:1])
                ref=model(rq*0 if masked else rq,rz,ry,rz+1,rz,rz,'act').cpu().numpy()
                np.testing.assert_allclose(ref,b[key+'ref'],atol=1e-4,rtol=1e-5)
                np.testing.assert_array_equal(ref.argmax(1),b[key+'ref'].argmax(1))
                prefix=f'{e}_{m}_'
                out[prefix+'ref']=ref
                if not fit:
                    first=model(x,zero,torch.zeros_like(y[:,0]),zero,zero,zero,'act')
                    out[prefix+'first']=first.cpu().numpy()
                if e==316:continue
                # Evaluate each candidate on its own observed transition only.
                a=grid.repeat(len(x))[:,None]
                z=torch.zeros_like(a)
                p=model(x.repeat_interleave(13,0),a,y.flatten(0,1),z+1,z,z,'act').view(len(q),13,13)
                out[m+'_logits']=p.cpu().numpy()
                net=selector()
                if fit:
                    hit=b['hit']
                    label=hit | np.take_along_axis(hit,p.argmax(2).cpu().numpy(),axis=1)
                    out[m+'_labels']=label
                    with torch.enable_grad():
                        target=tensor(label)
                        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
                        batches=torch.randint(len(q),(400,128),device='cuda')
                        losses=[]
                        for step,ids in enumerate(batches):
                            if step%100==0:check()
                            opt.zero_grad(set_to_none=True)
                            loss=F.binary_cross_entropy_with_logits(net(q[ids]),target[ids])
                            loss.backward()
                            opt.step()
                            losses.append(loss.detach())
                        out[m+'_loss']=torch.stack(losses).cpu().numpy()
                    for k,v in net.state_dict().items():out[m+'_net_'+k]=v.cpu().numpy()
                    print('fit',seed,m,float(out[m+'_loss'][-1]),flush=True)
                else:
                    net.load_state_dict({k:torch.from_numpy(b['fit_'+str(seed)+'_'+m+'_net_'+k]) for k in net.state_dict()})
                out[m+'_choice']=net.eval()(q).cpu().numpy()
                assert np.isfinite(out[m+'_choice']).all()
    out['seconds']=time.monotonic()-start
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as h:np.savez_compressed(h,**out)
    tmp.replace(dest)
    print('complete',seed,sha(dest),flush=True)
if __name__=='__main__':main()
