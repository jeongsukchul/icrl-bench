"""One seed per locked V100. No oracle input in the inverse model."""
from bar_frame import *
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
        self.gauss=nn.Linear(64,2)
        self.register_buffer('mask',torch.tensor([[False,True],[False,False]]))
    def forward(self,q,a,y,seen,z,t,mode):
        past,q=q
        # prior trial token, followed by a query. Dynamics cannot see y.
        zero=torch.zeros_like(t)
        if mode=='dyn':
            h=torch.cat([past,a,torch.zeros_like(y),zero,torch.zeros_like(z),zero,zero],1)
        else:
            h=torch.cat([past,a*seen,y*seen,seen,torch.zeros_like(z),zero,zero],1)
        flag=torch.full_like(t,2. if mode=='dyn' else 1.)
        query=torch.cat([q,zero,torch.zeros_like(y),zero,z,t,flag],1)
        x=self.enc(self.project(torch.stack([h,query],1)),mask=self.mask)[:,1]
        return {'gauss':self.gauss,'dyn':self.outcome,'fm':self.flow,'act':self.action}[mode](x)
def normal(data):
    x=torch.as_tensor(data,device=dev,dtype=torch.float32)
    return x

def frozen(name):
    saved=torch.load(src.D/f'{name}-{SEED}.pt',map_location=dev,weights_only=True)
    assert saved['manifest']==digest(src.D/'manifest.json') and saved['bank']==digest(src.D/'train.npz')
    model=Shared().to(dev)
    model.load_state_dict(saved['params'])
    return model.eval()
def gauss(params):
    return params[:,:1],F.softplus(params[:,1:]).clamp(.02,2.)
@torch.no_grad()
def evaluate(folder,h,level,noise_seed):
    u=h
    def norm(q):return (normal(q)-normal([0,.65,0]))/normal([.1,.05,.1])
    with np.load(folder/(h+'.npz')) as b,np.load(folder/(u+'.npz')) as target:
        shown=b['q'] if folder==src.D else frame(b['q'],h,level)
        past=q=norm(shown)
        y=normal(b['y'])/normal([.2,.2,1,1])
        truth=torch.as_tensor(label(b['z']),device=dev)
    a=torch.zeros_like(q[:,:1])
    seen=a+1
    r=y[:,6]
    rng=torch.Generator(device=dev).manual_seed(noise_seed+SEED)
    noise=torch.randn(128,32,device=dev,generator=rng).repeat_interleave(2,0)
    acts={'Truth':truth.cpu().numpy()}
    with np.load(src.D/'train.npz') as ref,np.load(folder/(h+'.npz')) as b:
        dist2=(((ref['y'][None,:,6]-b['y'][:,None,6])/[.2,.2,1,1])**2).sum(2)
        acts['Nearest']=label(ref['z'])[dist2.argmin(1)]
    for name in ('DPT','ASTEROID'):
        acts[name]=models[name]((past,q),a,r,seen,a,a,'act').argmax(1).cpu().numpy()
    point=models['Point']((past,q),a,r,seen,a,a,'fm').clamp(-1,1).cpu().numpy()
    mu,sd=gauss(models['Gaussian']((past,q),a,r,seen,a,a,'gauss'))
    gaussian=(mu+sd*noise).clamp(-1,1).cpu().numpy()
    z=noise.reshape(-1,1)
    qq,aa,rr,ss=[v.repeat_interleave(32,0) for v in (q,a,r,seen)]
    for i in range(16):
        z=z+models['FM']((past.repeat_interleave(32,0),qq),aa,rr,ss,z,aa+i/16,'fm')/16
    fm=z.clamp(-1,1).reshape(-1,32).cpu().numpy()
    assert all(np.isfinite(v).all() for v in (point,gaussian,fm))
    acts.update(Point=label(point[:,0]),FMMean=label(fm.mean(1)),FMMode=mode(fm),
                FMOne=label(fm[:,0]),GaussianMode=mode(gaussian))
    with np.load(folder/(h+'.npz')) as b,np.load(folder/(u+'.npz')) as target:
        for m in METHODS:
            guard()
            j=acts[m].copy()
            j[b['hit'][:,6]]=-1
            choice=np.stack([np.full(256,6),j],axis=1)
            samples={'FM':fm,'Gaussian':gaussian,'Point':point}.get(family(m),np.empty((256,0)))
            if folder==src.D:
                file=src.dst(SEED,m,h)
                assert digest(file)==original[file.name]
                with np.load(file) as old:
                    np.testing.assert_array_equal(old['choice'],choice)
                    np.testing.assert_array_equal(old['samples'],samples)
                    assert old['model']==digest(src.source(SEED,m,h))
                continue
            file=dst(SEED,m,sp)
            def values(k):
                return np.stack([b[k][:,6],np.where(j<0,0,target[k][np.arange(256),j])],1)
            row=dict(shown=shown,choice=choice,samples=samples,success=values('hit'),returns=values('ret'),
                     seed=SEED,method=m,split=sp,history=b['seed'],query=target['seed'],
                     manifest=digest(D/'manifest.json'),replay=18)
            if not file.exists():write(file,**row)
            with np.load(file) as archive:
                for key,val in row.items():np.testing.assert_array_equal(val,archive[key])
verify()
models={m:frozen(m) for m in FITS}
original=read(src.D/'check.json')['sha256']
for t in ES:evaluate(src.D,t,t,2027040306)
log(f's{SEED} E306 18 selections match the stored samples')
for sp,(h,u) in COND.items():evaluate(D,h,u,2027230313)
log(f's{SEED} 6 conditions complete')
