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
    dirs=[bank.parent,home/'icrl_fixed_20261221'/b,home/'e30_darkpoint_all_1218'/b,home/'icrl_fixed_20261221'] if rem else [repo,repo/b,repo/b.parent,repo/b/'reports/E316']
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
    assert rem==(seed>=81)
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
    with np.load(bank) as b:
        q,y=inputs(b['q'],b['y'])
        hit=tensor(b['hit']).bool()
        lab=torch.as_tensor(b['lab'],device='cuda',dtype=torch.long)
        grid=tensor(b['grid'])
        evalq,evaly=inputs(b['evalq'],b['evaly'])
        methods=b['methods'].tolist()
    zero=torch.zeros_like(q[:,:1])
    rng=torch.Generator(device='cuda').manual_seed(306000+seed)
    batches=torch.randint(len(q),(1200,128),device='cuda',generator=rng)
    flags=torch.randint(2,(1200,128),device='cuda',generator=rng).bool()
    rounds=torch.rand(1200,128,device='cuda',generator=rng)
    def cpu(a):return a.detach().cpu().numpy()
    rows=dict(seed=seed,name=name,uuid=uid,signature=signature,torch_version=str(torch.__version__),
              batches=cpu(batches),flags=cpu(flags),rounds=cpu(rounds))
    def save(f,data):
        tmp=f.with_suffix('.tmp')
        with tmp.open('wb') as h:np.savez_compressed(h,**data)
        tmp.replace(f)
    for m in methods:
        check()
        path=bank.parent/(dest.stem+'-'+m+'.npz')
        if not path.exists():
            controlled=m.startswith('Fix') or m=='Mix'
            masked=controlled or m=='DPTMask'
            direct=m!='ASTEROID'
            common=~hit[:,5:8].any(1)
            assert common.sum().item()==283
            x=q*0 if masked else q
            torch.manual_seed(seed)
            model=Shared().to('cuda')
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            ids=[5,6,7] if m=='Mix' else [int(m[-1]) if m.startswith('Fix') else 6]
            pools=[torch.full_like(lab,c) for c in ids] if direct else [lab]
            stats=[];seen_count=[]
            start=time.monotonic()
            for u in range(1200):
                if u%50==0:check()
                if not direct and u in (400,800):
                    with torch.no_grad():
                        first=model(x,zero,torch.zeros_like(y[:,0]),zero,zero,zero,'act').argmax(1)
                    pools.append(first)
                w=batches[u]
                j=torch.stack(pools)[(rounds[u]*len(pools)).long(),w]
                seen=(flags[u]&(common[w] if controlled else ~hit[w,j]))[:,None].float()
                seen_count.append(seen.sum())
                a=grid[j,None]
                empty=torch.zeros_like(a)
                loss=F.cross_entropy(model(x[w],a,y[w,j],seen,empty,empty,'act'),lab[w])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if (u+1)%50==0:stats.append([u+1,loss.item()])
            elapsed=time.monotonic()-start
            assert np.isfinite(stats).all()
            model.eval()
            with torch.no_grad():
                a=torch.zeros_like(evalq[:,:1])
                logits=torch.stack([model(evalq*0 if masked else evalq,a+grid[c],evaly[:,c-5],a+1,a,a,'act') for c in (5,6,7)])
            result=dict(logits=cpu(logits),history=cpu(torch.stack(pools)),seconds=elapsed,
                        seen=cpu(torch.stack(seen_count)),logs=np.array(stats),masked=masked)
            result.update({'param_'+k:cpu(v) for k,v in model.state_dict().items()})
            save(path,dict(signature=signature,seed=seed,method=m,**result))
            print(time.strftime('%FT%T'),seed,m,elapsed,flush=True)
        with np.load(path) as b:
            assert b['signature']==signature and b['seed']==seed and b['method']==m
            rows.update({m+'_'+k:b[k] for k in b.files if k not in ('signature','seed','method')})
    save(dest,rows)
    print('complete',seed,sha(dest),flush=True)
if __name__=='__main__':main()
