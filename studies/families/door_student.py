"""E235: one executed command for every student. No test-time access to mechanism labels."""
from door_data import *
from torch import nn
import torch.nn.functional as F

def mlp(i,o):
    return nn.Sequential(nn.Linear(i,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,o))
class History(nn.Module):
    """Only prior contacts are visible, plus a current-query self token."""
    def __init__(self,out,flow=False):
        super().__init__()
        self.q=nn.Linear(O+(Z+1 if flow else 0),64)
        self.k=nn.Linear(H,64)
        self.pos=nn.Parameter(.02*torch.randn(20,64))
        self.att=nn.MultiheadAttention(64,4,batch_first=True)
        self.ff=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))
        self.pred=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,out))
    def forward(self,x,h,n,*extra):
        q=self.q(torch.cat([x,*extra],-1))[:,None,:]+self.pos[:1]
        mem=torch.cat([q,self.k(h)+self.pos[1:]],1)
        mask=torch.arange(20)[None,:]>n[:,None]
        v=q+self.att(q,mem,mem,key_padding_mask=mask,need_weights=False)[0]
        return self.pred(v+self.ff(v))[:,0]
def make(name):
    if name=='Controller':return mlp(Z+O,6)
    if name=='Evidence':return mlp(Z+O+6,12)
    return History({'Point':Z,'Gaussian':Z*2,'GMM4':4*(Z*2+1),'FM':Z}.get(name,6),name=='FM')
def mixture(params):
    b=len(params)
    v=params.view(b,-1,2*Z+(params.shape[-1]!=2*Z))
    mu,ls=v[:,:,:Z],v[:,:,Z:2*Z].clamp(-4,2)
    w=v[:,:,2*Z] if v.shape[1]>1 else torch.zeros((b,1))
    return mu,ls,w
def loss(net,name,data):
    x,h,n,a,z=data
    if name=='Controller':return F.mse_loss(net(torch.cat((x,z),1)),a)
    if name=='Evidence':
        ix=torch.randint(len(x),(64,))
        return F.mse_loss(net(torch.cat((z[ix],h[ix,:-12]),1)),h[ix,-12:])
    j=torch.randint(len(x),(64,))
    x,h,n,a,z=[q[j] for q in data]
    if name=='FM':
        noise=torch.randn_like(z);t=torch.rand(len(x),1)
        return F.mse_loss(net(x,h,n,noise.lerp(z,t),t),z-noise)
    params=net(x,h,n)
    if name in ('Gaussian','GMM4'):
        mu,ls,w=mixture(params)
        ll=-(ls+.5*((z[:,None]-mu)*(-ls).exp()).square()).sum(2)
        return -torch.logsumexp(F.log_softmax(w,1)+ll,1).mean()/Z
    return F.mse_loss(params,z if name=='Point' else a)
def inputs(s,blocks):
    with contextlib.ExitStack() as stack:
        arrays=[stack.enter_context(np.load(dataset(s,b))) for b in blocks]
        return tuple(torch.from_numpy(np.concatenate([a[k] for a in arrays])) for k in ('x','h','n','a','z'))
def fit(name,net,data,steps,s,opt=None):
    if opt is None:opt=torch.optim.Adam(net.parameters(),lr=.001)
    net.train()
    if name=='Evidence':
        x,h,n,a,z=data
        j=torch.where(n>0)[0]
        data=(x[j],h[j,n[j]-1],n[j],a[j],z[j])
    values=[]
    for it in range(steps):
        if it%100==0:guard()
        if name=='Controller':
            ix=torch.randint(len(data[0]),(64,))
            batch=tuple(q[ix] for q in data)
        else:batch=data
        v=loss(net,name,batch)
        opt.zero_grad();v.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();values.append(v.item())
    print(time.strftime('%T'),name,s,len(data[0]),steps,np.mean(values[-30:]),flush=True)
    file=M/f's{s}-{name}-{len(data[0])}.json'
    write(file,dict(loss=values,parameters=sum(p.numel() for p in net.parameters())))
    net.eval()
def checkpoint(s,name):return M/f's{s}-{name}.pt'
def save(s,name,net):
    f=checkpoint(s,name);tmp=f.with_suffix('.tmp')
    torch.save(net.state_dict(),tmp);tmp.replace(f)
def restore(s,name):
    net=make(name)
    net.load_state_dict(torch.load(checkpoint(s,name),map_location='cpu',weights_only=True))
    return net.eval()
class Actor:
    def __init__(self,name,net,ctrl=None,ev=None):
        self.name,self.net,self.ctrl,self.ev=name,net,ctrl,ev
        self.choices=[]
    @torch.inference_mode()
    def __call__(self,x,h,n):
        x,h,n=torch.from_numpy(x)[None],torch.from_numpy(h)[None],torch.tensor([n])
        if self.ctrl is None:return self.net(x,h,n)[0].numpy()
        if self.name.startswith('FM'):
            z=torch.randn(4,Z)
            for j in range(8):
                z=z+self.net(x.expand(4,-1),h.expand(4,-1,-1),n.expand(4),z,torch.full((4,1),j/8.))/8
            best=0
            if self.ev is not None and n.item():
                past=h[0,:n.item()]
                features=torch.cat([z[:,None,:].expand(-1,len(past),-1),past[None,:,:-12].expand(4,-1,-1)],2)
                err=(self.ev(features)-past[None,:,-12:]).square().mean((1,2))
                assert torch.isfinite(err).all()
                best=int(err.argmin())
            self.choices.append(best)
            z=z[best:best+1]
        elif self.name=='Point':z=self.net(x,h,n)
        else:
            mu,ls,w=mixture(self.net(x,h,n))
            k=torch.multinomial(w.softmax(1),1).item()
            z=mu[:,k]+ls[:,k].exp()*torch.randn(1,Z)
        return self.ctrl(torch.cat([x,z],1))[0].numpy()
def wait_for(s,blocks):
    while not all(dataset(s,b).exists() for b in blocks):
        guard();time.sleep(10)
def train(s):
    demo=['shared0','demo1','demo2'];student=['shared0','student1','student2']
    wait_for(s,demo[:1])
    for name,blocks in [('ASTEROID',student),('DPT',demo)]:
        torch.manual_seed(s)
        net=make(name);opt=torch.optim.Adam(net.parameters(),lr=.001)
        for i,b in enumerate(blocks):
            if i and name=='ASTEROID':collect(s,b,Actor(name,net))
            wait_for(s,[b])
            torch.manual_seed(s*100+i)
            fit(name,net,inputs(s,blocks[:i+1]),300,s,opt)
            save(s,name+'Round'+str(i),net)
        save(s,name,net)
    data=inputs(s,student)
    for name in ['DPTReplay','Controller','Evidence','Point','Gaussian','GMM4','FM']:
        torch.manual_seed(s);net=make(name)
        torch.manual_seed(s*100);fit(name,net,data,900,s);save(s,name,net)
    print('trained',s,flush=True)
def actor(s,name):
    if name in METHODS[:3]:return Actor(name,restore(s,name))
    return Actor(name,restore(s,'FM' if name=='FMVerify' else name),restore(s,'Controller'),
                 restore(s,'Evidence') if name=='FMVerify' else None)
def test(s,name):
    policy=Policy(actor(s,name))
    with policy.install():
        for i in range(len(CASES)):
            if dst(name,s,i).exists():continue
            policy.actor.choices=[]
            evaluate(None,name,s,i)
            if name.startswith('FM'):
                print('choices',i,policy.actor.choices,flush=True)
if __name__=='__main__':
    s=int(sys.argv[1])
    if len(sys.argv)==2:train(s)
    else:test(s,sys.argv[2])
