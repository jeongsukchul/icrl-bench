"""Causal episode plan distillation, matched offline data and paired evaluation."""
import sys,copy
import torch
from torch import nn
from screen_world import World
from screen_spec import *
from common import write,note
torch.set_num_threads(1)

class Est(nn.Module):
    def __init__(self,w,model):
        super().__init__()
        self.model=model
        self.embed=nn.Linear(w.d+w.f+4,48)
        self.pos=nn.Parameter(.02*torch.randn(1,w.k,48))
        self.block=nn.TransformerEncoderLayer(48,4,96,dropout=0,batch_first=True,norm_first=True)
        self.mask=torch.ones(w.k,w.k,dtype=torch.bool).triu(1)
        self.head=nn.Sequential(nn.Linear(48+((w.d+1) if model=='fm' else 0),96),nn.SiLU(),
                                nn.Linear(96,w.d*(2 if model=='gaussian' else 1)))
    def history(self,h):
        return self.block(self.embed(h)+self.pos,src_mask=self.mask)
    def loss(self,h,k,z):
        c=self.history(h)[torch.arange(len(k)),k]
        if self.model=='fm':
            t=torch.rand(len(z),1)
            x=torch.randn_like(z)
            return (self.head(torch.cat([c,x+t*(z-x),t],1))-(z-x)).square().mean()
        if self.model=='gaussian':
            mu,ls=self.head(c).chunk(2,-1)
            ls=ls.clamp(-4,1)
            return (ls+.5*((mu-z)*(-ls).exp()).square()).mean()
        return (self.head(c)-z).square().mean()
    @torch.no_grad()
    def draw(self,c,x):
        if self.model=='fm':
            for i in range(16):
                t=torch.full_like(x[...,:1],i/16)
                x=x+self.head(torch.cat([c,x,t],-1))/16
            return x
        if self.model=='gaussian':
            mu,ls=self.head(c).chunk(2,-1)
            return mu+ls.clamp(-4,1).exp()*x
        return self.head(c)

class Adapt(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d+48,96),nn.SiLU(),nn.Linear(96,d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,c,x):
        return x+self.net(torch.cat([c,x],-1))

@torch.no_grad()
def rollout(w,ids,seed,est=None,actor=None,hold=False,prior=None):
    rng=np.random.default_rng(seed)
    n=len(ids)
    h=torch.zeros(n,w.k,w.d+w.f+4)
    noise=rng.standard_normal((n,w.k,w.d),dtype='f')
    found=np.zeros(n,bool)
    saved=np.zeros((n,w.d),'f')
    data=[]
    for k in range(w.k):
        if prior is not None:
            plan=prior[rng.integers(len(prior),size=n)]
            plan=np.where(found[:,None],saved,plan)
        elif est is None:plan=w.z[ids]
        else:
            c=est.history(h)[:,k]
            x=np.where(found[:,None],saved,noise[:,k]) if hold else noise[:,k]
            z=est.draw(c,torch.from_numpy(x))
            plan=(actor(c,z) if actor else z).numpy()
        summary,r,y,cost,length=w.roll(ids,k,plan)
        if k+1<w.k:h[:,k+1]=torch.from_numpy(summary)
        saved[y&~found]=(plan if prior is not None else noise[:,k])[y&~found]
        found|=y
        data.append((r,y,cost,length,plan))
    return h,dict(zip(('reward','success','cost','length','plan'),[np.stack(v,1) for v in zip(*data)]))

def fit(w,h,s,model):
    torch.manual_seed(s)
    est=Est(w,model)
    opt=torch.optim.AdamW(est.parameters(),lr=.001)
    logs=[]
    for i in range(1500):
        ix=torch.randint(w.n,(64,))
        loss=est.loss(h[ix],torch.randint(w.k,(64,)),torch.from_numpy(w.z)[ix])
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(est.parameters(),1)
        opt.step()
        if (i+1)%50==0:logs.append(dict(update=i+1,loss=loss.item()))
    return est.eval(),logs

def student(w,h,s,est,arm):
    torch.manual_seed(200+s)
    actor=Adapt(w.d)
    opt=torch.optim.AdamW(actor.parameters(),lr=.001)
    steps=0;logs=[]
    for block,ids in enumerate(np.random.default_rng(800+s).permutation(w.n).reshape(4,128)):
        check(w.e)
        if arm in ('OnPolicy','Both'):
            history,data=rollout(w,ids,2000+s+block,est,actor)
            steps+=int(data['length'].sum())
            y=torch.from_numpy(w.z[ids])
        else:history,y=h,torch.from_numpy(w.z)
        with torch.no_grad():
            c=est.history(history).flatten(0,1)
            y=y.repeat_interleave(w.k,0)
            # Fresh independent pairs for each SGD sample, same history within a pair.
            ix=torch.randint(len(y),(250*64,))
            z=torch.stack([torch.cat([est.draw(c[j],torch.randn_like(y[j])) for j in ix.split(1024)]) for _ in range(2)])
        for i,j in enumerate(ix.split(64)):
            x=z[:,64*i:64*(i+1)]
            p=actor(c[j].expand(2,-1,-1),x)
            mse=(p-y[j]).square().mean()
            rel=((p[0]-p[1])-(x[0]-x[1])).square().mean()
            loss=mse+5*rel*(arm in ('Relation','Both'))
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(actor.parameters(),1);opt.step()
            if (i+1)%50==0:logs.append(dict(update=250*block+i+1,loss=loss.item(),mse=mse.item(),relation=rel.item(),steps=steps))
    return actor,logs

@torch.no_grad()
def probe(w,h,est,policies):
    c=est.history(h).flatten(0,1)
    g=torch.Generator().manual_seed(es(w.e)+9000)
    x=torch.randn(len(c),32,w.d,generator=g)
    c=c[:,None].expand(-1,32,-1)
    z=torch.cat([est.draw(c[i:i+64],x[i:i+64]) for i in range(0,len(c),64)])
    def label(p):
        if w.e==72:return p[...,:4].argmax(-1)
        if w.e==75:return p[...,:3].argmax(-1)
        return np.floor((np.arctan2(p[...,1],p[...,0])+np.pi)*4/np.pi)%8
    def diff(x):
        l=label(x)
        return (l[...,::2]!=l[...,1::2]).mean(-1)
    result={}
    for arm,actor in policies.items():
        a=actor(c,z).numpy() if actor else z.numpy()
        stats=diag(z.numpy(),a,z.numpy())
        stats.update(diff=diff(a),refdiff=diff(z.numpy()))
        result[arm]={k:v.reshape(w.n,w.k,*v.shape[1:]) for k,v in stats.items()}
    return result

def main(e,s):
    check(e)
    world=World(e,'train')
    folder=ROOT/f'raw/E{e}-{s}'
    folder.mkdir(exist_ok=False)
    h,offline=rollout(world,np.arange(512),s+500,prior=world.z)
    n=int(offline['length'].sum())
    write(folder/'train.npz',task=world.task,z=world.z,h=h.numpy(),**offline)
    tests={}
    keys=set(map(bytes,world.task))
    for i,sp in enumerate(SPLITS):
        w=World(e,sp)
        assert not keys.intersection(map(bytes,w.task))
        keys.update(map(bytes,w.task))
        hist,behavior=rollout(w,np.arange(w.n),es(e)+i+100,prior=world.z)
        write(folder/(sp+'.npz'),h=hist.numpy(),task=w.task,**behavior)
        tests[sp]=(w,hist,es(e)+i+200)
    logs={}
    for a in ('True','Point','Direct',*models):
        check(e);note(e,s,a)
        est=None
        if a!='True':
            est,logs[a]=fit(world,h,s+int(a=='Direct')*1000,a)
            torch.save(est.state_dict(),folder/(a+'.pt'))
        policies={'Frozen':None}
        if a in models:
            for arm in arms[1:]:
                note(e,s,a,arm)
                policies[arm],logs[a+arm]=student(world,h,s,est,arm)
                torch.save(policies[arm].state_dict(),folder/(a+arm+'.pt'))
        for sp,(w,hist,ev) in tests.items():
            extra=probe(w,hist,est,policies) if a in models else {}
            for arm,actor in policies.items():
                for hold in ([False,True] if a in models else [False]):
                    name=a+arm+('Hold' if hold else 'Base') if a in models else a
                    _,data=rollout(w,np.arange(w.n),ev,est,actor,hold)
                    if hold:
                        before=np.cumsum(base['success'],1)==base['success']
                        for key in data:np.testing.assert_allclose(data[key][before],base[key][before],atol=1e-6)
                    else:base=data
                    write(path(e,s,name,sp),**data,seed=s,eval_seed=es(e),split=sp,ids=w.task,starts=w.starts,
                          spec=sha(SPEC),budget=0 if e==75 else -1,**({} if hold else extra.get(arm,{})))
        write(folder/'log.json',offline=n,logs=logs)
    write(ROOT/f'raw/E{e}-{s}-fit.json',offline=n,logs=logs,sha={f.name:sha(f) for f in folder.iterdir()})
    note(e,s,'done')

if __name__=='__main__':main(*map(int,sys.argv[1:]))
