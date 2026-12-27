from bar_new import *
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
def evaluate(net,name,rng_seed,bank):
    q,y,_,hit=bank
    size=len(q)
    rng=torch.Generator(device=dev).manual_seed(rng_seed)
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
        if k and name=='Guided':
            z=z.detach().requires_grad_()
            target=response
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
def frozen(fam):
    net=Shared().to(dev)
    model=torch.load(OLD/f'{fam}-{SEED}.pt',map_location=dev,weights_only=True)
    assert model['manifest']==digest(OLD/'manifest.json')
    net.load_state_dict(model['params'])
    return net.eval()
verify()
joint=frozen('Joint')
train=load('train')
a=[]
for rep in range(8):
    guard()
    noise=2026740303+SEED+1000*rep
    x,y=[evaluate(joint,m,noise,train)['choice'] for m in ('Joint','Guided')]
    np.testing.assert_array_equal(x[:,0],y[:,0])
    a.append(np.stack([x[:,0],x[:,1],y[:,1]],1))
cal=D/f'calibration-{SEED}.npz'
if not cal.exists():write(cal,actions=np.stack(a))
with np.load(cal) as c:np.testing.assert_array_equal(c['actions'],np.stack(a))
shift,outward=rules(SEED)
models={m:frozen(m) for m in ('DPT','ASTEROID','FM')}
models['Joint']=joint
for sp in SPLITS:
    bank=load(sp)
    noise=2026730303+SEED+1000*(sp=='OOD')
    pred={}
    with np.load(D/(sp+'.npz')) as b:
        for m in METHODS:
            guard()
            f=dst(SEED,m,sp)
            fam=m if m in models else 'Joint'
            if m in ('TrainShift','Outward'):
                r=pred['Joint']
            else:
                r=evaluate(models[fam],m,noise,bank)
            pred[m]=r
            if f.exists():continue
            prob=dist(r['choice'],m,shift,outward)
            write(f,**r,prob=prob,active=r['choice']>=0,success=(prob*b['hit'][:,None]).sum(2),
                returns=(prob*b['ret'][:,None]).sum(2),world=b['seed'],manifest=digest(D/'manifest.json'),
                bank=digest(D/(sp+'.npz')),seed=SEED,model=digest(OLD/f'{fam}-{SEED}.pt'),method=m,split=sp)
log(f's{SEED} frozen evaluation complete')
