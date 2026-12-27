"""E173. Terminal HiddenRoute command task. One padded token per completed attempt."""
import sys,time,os
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from length_spec import *

K=20
W=75
D=W*5+3
def hot(a):return F.one_hot(a,3).float()

def world(n,seed,L,scale):
    # Keep prefixes of the same disturbance tape at every command length.
    gen=torch.Generator().manual_seed(seed)
    gate=torch.randint(3,(n,),generator=gen)
    y=1.5*torch.rand(n,1,generator=gen)-.75
    wind=(torch.rand(n,K,W,generator=gen)*2-1)*scale
    return torch.cat([hot(gate),y],1),wind[:,:,:L].contiguous()

def context(n):
    return torch.zeros(n,K,D),torch.zeros(n,4),torch.zeros(n,4,dtype=torch.bool)

def observe(state,target,wind,gate,u,k,last=False):
    # Success and cost are revealed only at the end. Never give the error to the agent.
    hist,v,mask=state
    y=u+wind
    ix=slice(-1,None) if last else slice(None)
    unsafe=(gate[:,ix]!=target[:,:3].argmax(1,keepdim=True)).any(1)
    hit=(~unsafe)&((y[:,ix]-target[:,3:]).abs().mean(1)<.115)
    record=torch.cat([hot(gate),u[:,:,None],wind[:,:,None]],2).flatten(1)
    hist[:,k,:record.shape[1]]=record
    hist[:,k,-3:]=torch.stack([unsafe.float(),hit.float(),torch.full_like(u[:,0],(k+1)/K)],1)
    new=torch.cat([hot(gate[:,-1]),y[:,ix].mean(1,keepdim=True)],1)
    update=torch.cat([(~unsafe)[:,None].expand(-1,3),hit[:,None]],1)&~mask
    v[update]=new[update]
    mask.logical_or_(update)
    return hit,unsafe

def archive(seed,L):
    n=1024
    z,w=world(n,seed+45000,L,.12)
    state=context(n)
    hist,v,mask=state
    vals=[]; masks=[]
    rng=torch.Generator().manual_seed(50100+seed)
    for k in range(K):
        vals.append(v.clone());masks.append(mask.clone())
        g=torch.randint(3,(n,),generator=rng)
        y=torch.rand(n,1,generator=rng)*1.5-.75
        g=torch.where(mask[:,0],v[:,:3].argmax(1),g)
        y=torch.where(mask[:,3:],v[:,3:],y)
        observe(state,z,w[:,k],g[:,None].expand(-1,L),y-w[:,k],k)
    return hist,torch.stack(vals,1),torch.stack(masks,1),z,w

class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(32,16)
        self.kv=nn.Linear(32,32)
        self.out=nn.Linear(16,32)
        self.ff=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
    def forward(self,h,x,m):
        b=len(h)
        keys,values=self.kv(x).reshape(b,x.shape[1],2,2,8).unbind(2)
        a=(self.q(h).view(b,1,2,8)*keys).sum(-1)*.35355339
        att=a.masked_fill(~m[:,:,None],-1e8).softmax(1)*m[:,:,None]
        h=h+self.out((att[:,:,:,None]*values).sum(1).flatten(1))
        return h+self.ff(h)

class Estimator(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.direct=name in BASE
        self.embed=nn.Sequential(nn.Linear(D,32),nn.SiLU(),nn.Linear(32,32))
        self.init=nn.Linear(9,32)
        self.read=nn.ModuleList([Read(),Read()])
        self.head=nn.Sequential(nn.Linear(34 if self.direct else 32,64),nn.SiLU(),
                                nn.Linear(64,{'GMM4':36,'Gaussian':9}.get(name,4)))
        if name=='FM':
            self.query=nn.Linear(5,32)
            self.flow=Read()
    def features(self,x,v,m,i):
        valid=torch.arange(K)[None]<i[:,None]
        ctx=self.embed(x.masked_fill(~valid[:,:,None],0))
        h=self.init(torch.cat([v,m.float(),i[:,None]/K],1))
        for read in self.read:h=read(h,ctx,valid)
        return h,ctx,valid
    def vel(self,feat,z,t):
        h,ctx,valid=feat
        return self.head(self.flow(h+self.query(torch.cat([z,t],1)),ctx,valid))
    def loss(self,feat,z,obs):
        h=feat[0]
        if self.direct:return action_loss(self.head(torch.cat([h,obs],1)),z,obs)
        if self.name=='FM':
            eps=torch.randn_like(z); t=torch.rand(len(z),1)
            return (self.vel(feat,eps.lerp(z,t),t)-(z-eps)).square().mean()
        pred=self.head(h)
        if self.name=='Point':return (pred-z).square().mean()
        p=pred.reshape(len(h),-1,9)
        logstd=p[:,:,5:].clamp(-5,2)
        ll=-.5*((z[:,None]-p[:,:,1:5])*torch.exp(-logstd)).square()-logstd-.91893853
        return -torch.logsumexp(ll.sum(-1)+p[:,:,0].log_softmax(1),1).mean()/4
    def draw(self,feat,eps,uniform):
        n=len(eps)
        if self.name=='FM':
            z=eps
            for t in range(16):
                z=z+self.vel(feat,z,z.new_full((n,1),t/16))/16
        else:
            z=self.head(feat[0])
            if self.name!='Point':
                p=z.reshape(n,-1,9)
                ix=(p[:,:,0].softmax(1).cumsum(1)<uniform[:,None]).sum(1).clamp_max(p.shape[1]-1)
                p=p[torch.arange(n),ix]
                z=p[:,1:5]+p[:,5:].clamp(-5,2).exp()*eps
        return torch.cat([hot(z[:,:3].argmax(1)),z[:,3:].clamp(-.75,.75)],1)

def action_loss(out,z,obs):
    return F.cross_entropy(out[:,:3],z[:,:3].argmax(1))+(out[:,3]+obs[:,0]-z[:,3]).square().mean()

def queries(w):
    return torch.stack([w,torch.arange(w.shape[1])[None].expand_as(w)/W],2)

def commands(net,feat,w):
    y=net.head(torch.cat([feat[0][:,None,:].expand(-1,w.shape[1],-1),queries(w)],2))
    return y[:,:,:3].argmax(2),y[:,:,3].clamp(-1.1,1.1)

@torch.no_grad()
def collect(net,z,w,stage):
    n=len(z);state=context(n)
    for k in range(stage):
        if stage==1:
            g=z[:,:3].argmax(1,keepdim=True).expand_as(w[:,k])
            a=z[:,3:]-w[:,k]
        else:
            g,a=commands(net,net.features(*state,torch.full((n,),k)),w[:,k])
        if k==stage-1:return *state,z,w[:,k],torch.full((n,),k)
        observe(state,z,w[:,k],g,a,k)

def train(name,data,L,seed):
    check(173)
    d=modeldir(173,seed); tag=f'L{L:02d}'+name
    path=d/(tag+'.pt')
    torch.manual_seed(6000+seed)
    net=nn.Sequential(nn.Linear(6,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,4)) if name=='Control' else Estimator(name)
    if path.exists():
        pack=torch.load(path,weights_only=True)
        assert pack['protocol']==digest(PLAN)
        net.load_state_dict(pack['model'])
        return net.eval()
    h,v,m,z,w=data
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    start=time.monotonic()
    rows=[]; pieces=[]
    rng=torch.Generator().manual_seed(seed+7766)
    for t in range(1200):
        if name=='ASTEROID':
            if t%60==0:
                idx=torch.randperm(len(z),generator=rng)[:32]
                pieces.append(collect(net,z[idx],w[idx],t//60+1))
                pool=tuple(torch.cat(p) for p in zip(*pieces))
            b=torch.randint(len(pool[0]),(64,),generator=rng)
            x,val,mask,target,wind,k=[a[b] for a in pool]
        else:
            b=torch.randint(len(h),(64,),generator=rng)
            k=torch.randint(K,(64,),generator=rng)
            x,val,mask,target,wind=h[b],v[b,k],m[b,k],z[b],w[b,k]
        tick=torch.randint(L,(64,),generator=rng)
        obs=torch.stack([wind[torch.arange(64),tick],tick/W],1)
        if name=='Control':loss=action_loss(net(torch.cat([target,obs],1)),target,obs)
        else:loss=net.loss(net.features(x,val,mask,k),target,obs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (t+1)%100==0:
            check(173)
            rows.append({'train/updates':t+1,'train/loss':float(loss.detach()),'train/seconds':time.monotonic()-start})
    torch.save(dict(protocol=digest(PLAN),model=net.state_dict(),rows=rows),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    write(d/(tag+'.json'),sha=digest(path),rows=rows,protocol=digest(PLAN))
    note('trained',tag,seed,round(time.monotonic()-start,2))
    return net.eval()

@torch.no_grad()
def evaluate(nets,arm,z,w,L,es):
    n=len(z); last=arm.endswith('Last')
    arm=arm.removesuffix('Last')
    step=arm.endswith('Step')
    name=arm.removesuffix('Step').removesuffix('Hold')
    state=context(n)
    out=[]
    for k in range(K):
        rng=torch.Generator().manual_seed(es*100+k)
        wind=w[:,k]
        h,v,mask=state
        times=torch.full((n,),k)
        if name in BASE:
            net=nets[name]
            g,u=commands(net,net.features(*state,times),wind)
            if arm.endswith('Hold'):
                g=g[:,:1].expand_as(g)
                u=u[:,:1]+wind[:,:1]-wind
        else:
            if name=='Oracle':code=z
            elif name=='Uniform':
                code=torch.cat([hot(torch.randint(3,(n,),generator=rng)),torch.rand(n,1,generator=rng)*1.5-.75],1)
            else:
                net=nets[name]
                feat=net.features(*state,times)
                def one():
                    code=net.draw(feat,torch.randn(n,4,generator=rng),torch.rand(n,generator=rng))
                    return torch.where(mask,v,code)
                if step:
                    # Draw independent codes for each tick from the identical public prefix.
                    codes=[one() for _ in range(L)]
                    code=torch.stack(codes,1)
                else:code=one()
            if not step:
                if name!='Oracle':code=torch.where(mask,v,code)
                code=code[:,None].expand(-1,L,-1)
            a=nets['Control'](torch.cat([code,queries(wind)],2))
            g=a[:,:,:3].argmax(2);u=a[:,:,3].clamp(-1.1,1.1)
        r,c=observe(state,z,wind,g,u,k,last)
        out.append(torch.stack([r,c,(g!=g[:,:1]).any(1)],1))
    return torch.stack(out,1).numpy()

def run(seed,L):
    assert seed in SEEDS and L in LENS
    torch.set_num_threads(1)
    check(173)
    data=archive(seed,L)
    nets={m:train(m,data,L,seed) for m in FITS}
    for sp,scale in zip(SPLITS,(.12,.30)):
        es=DESIGN[173][1]+SPLITS.index(sp)
        z,w=world(256,es,L,scale)
        for arm in (*ARMS,*LAST):
            tag=f'L{L:02d}'+arm
            path=raw(173,seed,tag,sp)
            if path.exists():continue
            check(173)
            start=time.monotonic()
            result=evaluate(nets,arm,z,w,L,es)
            r,c,flip=result.transpose(2,0,1)
            write(path,protocol=digest(PLAN),seed=seed,eval_seed=DESIGN[173][1],method=tag,split=sp,
                  world=z.numpy(),wind=w.numpy(),reward=r.astype(float),success=r,cost=c.astype(float),
                  budget=np.zeros(len(r)),length=np.full_like(r,L,dtype=int),switch=flip,seconds=time.monotonic()-start)
            note(tag,seed,sp,'saved',round(time.monotonic()-start,2))
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
