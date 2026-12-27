from bar_twins import *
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
    with np.load((OLD if sp=='train' else D)/(sp+'.npz')) as b:
        q=(normal(b['q'])-normal([0,.65,0]))/normal([.1,.05,.1])
        y=normal(b['y'])/normal([.2,.2,1,1])
        return q,y,None,normal(b['hit']).bool()
grid=normal(GRID/.162)
def decode(z):return (z-grid).abs().argmin(1)
def frozen(fam):
    net=Shared().to(dev)
    model=torch.load(OLD/f'{fam}-{SEED}.pt',map_location=dev,weights_only=True)
    assert model['manifest']==digest(OLD/'manifest.json')
    net.load_state_dict(model['params'])
    return net.eval()
verify()
models={m:frozen(m) for m in METHODS[:4]}
for j,sp in enumerate(SPLITS):
    guard()
    q,y,_,hit=load(sp)
    w=torch.arange(256,device=dev)
    zero=torch.zeros_like(q[:,:1])
    seen=zero+1
    response=y[:,6]
    both=(~hit[:,6])&(~hit[w^1,6])
    rng=torch.Generator(device=dev).manual_seed(2026830304+SEED+1000*j)
    noise=torch.randn((128,1),device=dev,generator=rng).repeat_interleave(2,dim=0)
    def grad(z,target):
        latent=z.detach().clone().requires_grad_()
        pred=models['Joint'](q,zero,response,seen,latent,zero,'dyn')
        return torch.autograd.grad((pred-target).square().sum(),latent)[0]
    probe=grad(zero,response).cpu().numpy()[:,0]
    results={}
    for m in ('DPT','ASTEROID','FM','Joint','Swap','Guided','Outward','RandomTarget'):
        fam=m if m in models else 'Joint'
        net=models[fam]
        z=zero
        g=zero
        if m in ('DPT','ASTEROID'):
            with torch.no_grad():
                choice=net(q,zero,response,seen,zero,zero,'act').argmax(1)
        else:
            if m in ('FM','Joint'):
                z=noise.clone()
                with torch.no_grad():
                    for i in range(16):z=z+net(q,zero,response,seen,z,zero+i/16,'fm')/16
                    z=z.clamp(-1,1)
                if m=='Joint':joint=z
            else:
                z=joint
                if m in ('Guided','Swap'):
                    target=torch.where(both[:,None],response[w^1],response) if m=='Swap' else response
                    g=grad(joint,target)
                    z=(joint-.1*g).clamp(-1,1)
            choice=decode(z)
        first=hit[:,6].cpu().numpy()
        a=np.stack([np.full(256,6),choice.cpu().numpy()],axis=1)
        a[first,1]=-1
        p=dist(a,m)
        if m=='RandomTarget':p=(results['Swap']+results['Guided'])/2
        results[m]=p
        f=dst(SEED,m,sp)
        if f.exists():
            with np.load(f) as b:np.testing.assert_array_equal(b['prob'],p)
            continue
        with np.load(D/(sp+'.npz')) as b:
            write(f,choice=a,estimate=np.stack([np.zeros(256),np.where(first,0,z.cpu().numpy()[:,0])],1),
                gradient=np.stack([np.zeros(256),np.where(first,0,g.cpu().numpy()[:,0])],1),center_gradient=probe,
                prob=p,active=a>=0,success=(p*b['hit'][:,None]).sum(2),returns=(p*b['ret'][:,None]).sum(2),
                world=b['seed'],manifest=digest(D/'manifest.json'),bank=digest(D/(sp+'.npz')),seed=SEED,
                model=digest(OLD/f'{fam}-{SEED}.pt'),method=m,split=sp)
log(f's{SEED} paired evaluation complete')
