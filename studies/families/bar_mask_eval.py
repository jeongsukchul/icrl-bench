"""One seed per locked V100. No oracle input in the inverse model."""
from bar_mask import *
import numpy as np,torch,os,sys,hashlib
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
def normal(data):
    x=torch.as_tensor(data,device=dev,dtype=torch.float32)
    return x
def load(sp,folder,mask):
    with np.load(folder/(sp+'.npz')) as b:
        q=(normal(b['q'])-normal([0,.65,0]))/normal([.1,.05,.1])
        y=normal(b['y'])/normal([.2,.2,1,1])
        if mask:q=torch.zeros_like(q)
        return q,y,torch.as_tensor(label(b['z']),device=dev),normal(b['hit']).bool()
grid=normal(GRID/.162)
def decode(z):return (z-grid).abs().argmin(1)

def gauss(params):
    return params[:,:1],F.softplus(params[:,1:]).clamp(.02,2.)
def fit(name):
    guard()
    torch.manual_seed(SEED)
    model=Shared().to(dev)
    file=D/f'{name}Mask-{SEED}.pt'
    if file.exists():
        saved=torch.load(file,map_location=dev,weights_only=True)
        assert saved['manifest']==digest(D/'manifest.json') and saved['bank']==digest(src.D/'train.npz')
        model.load_state_dict(saved['params'])
        return model.eval()
    q,y,lab,hit=train
    zero=torch.zeros_like(q[:,:1])
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    stats=[]
    rng=torch.Generator(device=dev).manual_seed(306000+SEED)
    batches=torch.randint(len(q),(1200,128),device=dev,generator=rng)
    flags=torch.randint(2,(1200,128),device=dev,generator=rng).bool()
    pools=[lab] if name=='ASTEROID' else [torch.full_like(lab,6)]
    rounds=torch.rand(1200,128,device=dev,generator=rng)
    seen_count=[]
    start=time.monotonic()
    for u in range(1200):
        if not u%100:guard()
        if name=='ASTEROID' and u in (400,800):
            with torch.no_grad():
                first=model(q,zero,torch.zeros_like(y[:,0]),zero,zero,zero,'act').argmax(1)
                pools.append(first)
        w=batches[u]
        j=torch.stack(pools)[(rounds[u]*len(pools)).long(),w]
        seen=(flags[u]&~hit[w,j])[:,None].float()
        seen_count.append(seen.sum())
        a=grid[j,None]
        response=y[w,j]
        z=grid[lab[w],None]
        empty=torch.zeros_like(z)
        if name in ('ASTEROID','DPT'):
            loss=F.cross_entropy(model(q[w],a,response,seen,empty,empty,'act'),lab[w])
        elif name=='Point':
            loss=F.mse_loss(model(q[w],a,response,seen,empty,empty,'fm'),z)
        elif name=='Gaussian':
            mu,sd=gauss(model(q[w],a,response,seen,empty,empty,'gauss'))
            loss=(sd.log()+.5*((mu-z)/sd).square()).mean()
        else:
            t=torch.rand(128,1,device=dev,generator=rng)
            noise=torch.randn(128,1,device=dev,generator=rng)
            loss=F.mse_loss(model(q[w],a,response,seen,noise+t*(z-noise),t,'fm'),z-noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (u+1)%50==0:stats.append([u+1,loss.item()])
    assert np.isfinite(stats).all()
    prefix=torch.stack(pools).cpu().numpy()
    write(D/f'{name}Mask-{SEED}.json',logs=stats,seconds=time.monotonic()-start,second=int(torch.stack(seen_count).sum().item()),
          history=prefix.tolist(),student=int((len(pools)-1)*len(q)),labels=384,draws=153600,
          schedule=hashlib.sha256(batches.cpu().numpy().tobytes()+flags.cpu().numpy().tobytes()).hexdigest())
    tmp=file.with_suffix('.tmp')
    torch.save(dict(params=model.state_dict(),manifest=digest(D/'manifest.json'),bank=digest(src.D/'train.npz')),tmp)
    os.replace(tmp,file)
    log(f'{name}Mask s{SEED} 1200 updates')
    return model.eval()

@torch.no_grad()
def evaluate(sp,models,folder,mask):
    guard()
    q,y,truth,hit=load(sp,folder,mask)
    a=torch.zeros_like(q[:,:1])
    seen=a+1
    r=y[:,6]
    rng=torch.Generator(device=dev).manual_seed((2027040306 if folder==src.D else 2027270314)+SEED)
    noise=torch.randn(128,32,device=dev,generator=rng).repeat_interleave(2,0)
    acts={'Truth':truth.cpu().numpy()}
    with np.load(src.D/'train.npz') as ref,np.load(folder/(sp+'.npz')) as b:
        dist2=(((ref['y'][None,:,6]-b['y'][:,None,6])/[.2,.2,1,1])**2).sum(2)
        acts['Nearest']=label(ref['z'])[dist2.argmin(1)]
        if folder==D and not mask:
            dq=(ref['q'][None]-b['q'][:,None])/[.1,.05,.1]
            acts['NearestFull']=label(ref['z'])[(dist2+(dq**2).sum(2)).argmin(1)]
    for name in ('DPT','ASTEROID'):
        acts[name]=models[name](q,a,r,seen,a,a,'act').argmax(1).cpu().numpy()
    point=models['Point'](q,a,r,seen,a,a,'fm').clamp(-1,1).cpu().numpy()
    mu,sd=gauss(models['Gaussian'](q,a,r,seen,a,a,'gauss'))
    gaussian=(mu+sd*noise).clamp(-1,1).cpu().numpy()
    z=noise.reshape(-1,1)
    qq,aa,rr,ss=[v.repeat_interleave(32,0) for v in (q,a,r,seen)]
    for i in range(16):
        z=z+models['FM'](qq,aa,rr,ss,z,aa+i/16,'fm')/16
    fm=z.clamp(-1,1).reshape(-1,32).cpu().numpy()
    assert all(np.isfinite(v).all() for v in (point,gaussian,fm))
    acts.update(Point=label(point[:,0]),FMMean=label(fm.mean(1)),FMMode=mode(fm),
                FMOne=label(fm[:,0]),GaussianMode=mode(gaussian))
    with np.load(folder/(sp+'.npz')) as b:
        for key in acts:
            if mask and key in ('Truth','Nearest'):continue
            m=key+'Mask' if mask else key
            choice=np.stack([np.full(256,6),acts[key]],1)
            choice[b['hit'][:,6],1]=-1
            samples={'FM':fm,'Gaussian':gaussian,'Point':point}.get(family(key),np.empty((256,0)))
            if folder==src.D:
                f=src.dst(SEED,key,sp)
                assert original[f.name]==digest(f)
                with np.load(f) as old:
                    np.testing.assert_array_equal(choice,old['choice'])
                    np.testing.assert_array_equal(samples,old['samples'])
                continue
            f=dst(SEED,m,sp)
            p=dist(choice)
            row=dict(choice=choice,samples=samples,active=choice>=0,success=(p*b['hit'][:,None]).sum(2),
                  returns=(p*b['ret'][:,None]).sum(2),world=b['seed'],manifest=digest(D/'manifest.json'),
                  bank=digest(D/(sp+'.npz')),seed=SEED,model=digest(source(SEED,m,sp)),method=m,split=sp,
                  masked=mask,replay=18,geometry=q.cpu().numpy())
            if not f.exists():write(f,**row)
            with np.load(f) as old:
                for k,v in row.items():np.testing.assert_array_equal(old[k],v)
def frozen(name):
    ck=torch.load(src.D/f'{name}-{SEED}.pt',map_location=dev,weights_only=True)
    assert ck['manifest']==digest(src.D/'manifest.json') and ck['bank']==digest(src.D/'train.npz')
    net=Shared().to(dev)
    net.load_state_dict(ck['params'])
    return net.eval()
verify()
previous=read(D/'attempt1/complete.json')
for m in METHODS:
    if m.endswith('Mask'):continue
    for sp in SPLITS:
        f=dst(SEED,m,sp)
        assert previous[f.name]==digest(f)
log(f's{SEED} preserved 20 original-policy evaluations of the first run and checked hashes')
train=load('train',src.D,True)
assert torch.count_nonzero(train[0])==0
models={name:fit(name) for name in FITS}
for sp in SPLITS:evaluate(sp,models,D,True)
log(f's{SEED} full evaluation complete')
