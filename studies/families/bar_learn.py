"""One seed per locked V100. No oracle input in the inverse model."""
from bar_bank import D,ROOT,BANK,PLAN,guard,digest,read,write,SPLITS,GRID,log
import numpy as np,torch,os,sys
from torch import nn
import torch.nn.functional as F
SEED=int(sys.argv[1])
dev='cuda'
assert torch.cuda.device_count()==1 and 'V100' in torch.cuda.get_device_name()
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
class Shared(nn.Module):
    def __init__(self,d=1):
        super().__init__()
        self.project=nn.Linear(11+d,64)
        block=nn.TransformerEncoderLayer(64,4,128,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(block,2,norm=nn.LayerNorm(64),enable_nested_tensor=False)
        self.flow=nn.Linear(64,d)
        self.outcome=nn.Linear(64,4)
        self.action=nn.Linear(64,13)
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
        return {'dyn':self.outcome,'fm':self.flow,'act':self.action}[mode](x)
def normal(data):
    x=torch.as_tensor(data,device=dev,dtype=torch.float32)
    return x
def load(sp):
    with np.load(D/(sp+'.npz')) as b:
        q=(normal(b['q'])-normal([0,.65,0]))/normal([.1,.05,.1])
        y=normal(b['y'])/normal([.2,.2,1,1])
        return q,y,normal(b['z'])[:,None],normal(b['hit']).bool()
grid=normal(GRID/.162)
def decode(z):return (z-grid).abs().argmin(1)
def fit(name):
    guard()
    dst=D/f'{name}-{SEED}.pt'
    model=Shared().to(dev)
    if dst.exists():
        old=torch.load(dst,map_location=dev,weights_only=True)
        assert old['manifest']==digest(D/'manifest.json')
        model.load_state_dict(old['params'])
        return model.eval()
    q,y,z,success=train
    label=decode(z)
    rng=torch.Generator(device=dev).manual_seed(301000+SEED)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    logs=[]
    for u in range(1200):
        if u%100==0:guard()
        if name=='ASTEROID' and u%400==0:
            with torch.no_grad():
                zero=torch.zeros_like(z)
                first=label if u==0 else model(q,zero,y[:,0],zero,zero,zero,'act').argmax(1)
        w=torch.randint(512,(128,),device=dev,generator=rng)
        j=torch.randint(13,(128,),device=dev,generator=rng)
        if name=='ASTEROID':j=first[w]
        a=grid[j,None]
        target=y[w,j]
        seen=torch.randint(2,(128,1),device=dev,generator=rng).float()
        t=torch.rand((128,1),device=dev,generator=rng)
        zero=torch.zeros_like(t)
        if name in ('DPT','ASTEROID'):
            loss=F.cross_entropy(model(q[w],a,target,seen,zero,zero,'act'),label[w])
        else:
            noise=torch.randn((128,1),device=dev,generator=rng)
            v=z[w]-noise
            loss=F.mse_loss(model(q[w],a,target,seen,noise+t*v,t,'fm'),v)
        dyn=zero.mean()
        if name=='Joint':
            dyn=F.mse_loss(model(q[w],a,target,seen,z[w],zero,'dyn'),target)
        opt.zero_grad(set_to_none=True)
        (loss+.3*dyn).backward()
        opt.step()
        if (u+1)%50==0:logs.append([u+1,loss.item(),dyn.item()])
    assert np.isfinite(logs).all()
    write(D/f'{name}-{SEED}.json',logs=logs)
    tmp=dst.with_suffix('.tmp')
    torch.save(dict(params=model.state_dict(),logs=logs,manifest=digest(D/'manifest.json')),tmp)
    os.replace(tmp,dst)
    log(f'{name} s{SEED} 1200 updates')
    return model.eval()
def evaluate(net,name,sp,bank):
    q,y,_,hit=bank
    size=len(q)
    rng=torch.Generator(device=dev).manual_seed(2026630301+SEED+1000*(sp=='OOD'))
    w=torch.arange(size,device=dev)
    zero=torch.zeros_like(q[:,:1])
    a=zero;response=torch.zeros_like(y[:,0])
    choices=[];zs=[];grads=[]
    for k in range(2):
        seen=zero+k
        with torch.no_grad():
            z=zero
            if name in ('DPT','ASTEROID'):
                choice=net(q,a,response,seen,zero,zero,'act').argmax(1)
            else:
                z=torch.randn(zero.shape,device=dev,generator=rng)
                for i in range(16):
                    z=z+net(q,a,response,seen,z,zero+i/16,'fm')/16
                z=z.clamp(-1,1)
        grad=zero
        if k and name in ('Guided','Sham'):
            z=z.detach().requires_grad_()
            target=response
            if name=='Sham':
                donor=torch.randint(512,(size,),device=dev,generator=rng)
                target=train[1][donor,choices[0]]
            pred=net(q,a,response,seen,z,zero,'dyn')
            grad=torch.autograd.grad((pred-target).square().sum(),z)[0]
            z=(z.detach()-.1*grad).clamp(-1,1)
        if name not in ('DPT','ASTEROID'):choice=decode(z)
        choices.append(choice);zs.append(z[:,0]);grads.append(grad[:,0])
        a=grid[choice,None]
        response=y[w,choice]
    # Second queries for solved rows are masked away. Never count them as attempts.
    ans={k:torch.stack(v,1).detach().cpu().numpy() for k,v in [('choice',choices),('estimate',zs),('gradient',grads)]}
    solved=hit[w,choices[0]].cpu().numpy()
    for k in ans:ans[k][solved,1]=-1 if k=='choice' else 0
    return ans
guard()
train=load('train')
banks={sp:load(sp) for sp in SPLITS}
for fam in ('FM','Joint','DPT','ASTEROID'):
    torch.manual_seed(SEED)
    net=fit(fam)
    methods=('Joint','Guided','Sham') if fam=='Joint' else (fam,)
    for name in methods:
        for sp in SPLITS:
            guard()
            f=ROOT/'raw'/f'E301-{SEED}-{name}-{sp}.npz'
            if f.exists():continue
            r=evaluate(net,name,sp,banks[sp])
            write(f,**r,manifest=digest(D/'manifest.json'),bank=digest(D/(sp+'.npz')),seed=SEED,
                  model=digest(D/f'{fam}-{SEED}.pt'),method=name,split=sp)
log(f's{SEED} six paired arms complete')
