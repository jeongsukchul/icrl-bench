"""Offline distillation and representation comparison on controlled DarkPoint."""
from e45 import B,D,T,R,weights,headings,net,paired
import json,sys,time,os
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F

ARMS=['BC','Single','Multi','Cost','Local','Original']
METHODS=['Point','Gaussian','FM']
SAVE=B/'models'/'E46'
J,K=t.triu_indices(4,4,1)
MASK=t.tensor([[bool(n & 1<<i) for i in range(4)] for n in range(1,16)])
def message(*a):print(time.strftime('%T'),*a,flush=True)
def store(path,**kw):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**kw)
    tmp.replace(path)

def mlp(d,h,out,mid=nn.Tanh,last=nn.Identity):
    return nn.Sequential(nn.Linear(d,h),mid(),nn.Linear(h,h),mid(),nn.Linear(h,out),last())
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=mlp(18,128,32,nn.ELU,nn.Tanh)
        self.actor=mlp(58,128,2,last=nn.Tanh)
        self.cost=mlp(58,128,1)
    def decode(self,o,z):
        x=t.cat([o,z],-1)
        u=self.actor[:2](x)
        return self.actor[2:](u),self.cost(x).squeeze(-1),u

@t.no_grad()
def original(s):
    model=Model()
    w=weights(s)
    for part,key in zip((model.enc,model.actor,model.cost),('encoder','actor','cost_value')):
        for n in range(3):
            a=w[key]['params'][f'Dense_{n}']
            part[n*2].weight.copy_(t.tensor(a['kernel'].T))
            part[n*2].bias.copy_(t.tensor(a['bias']))
    return model.requires_grad_(False)
def layout(g,h):
    c=np.concatenate((g[:,:,None],np.broadcast_to(h[:,None],(len(g),4,8,2))),2)
    x=np.concatenate(((abs(g[:,0])-.7)*4,h.reshape(len(g),-1)/1.5),1)
    return t.tensor(c.reshape(len(g),4,18)/1.5,dtype=t.float32),t.tensor(x,dtype=t.float32)
def maps(s,split):
    ref=np.load(D/f'E44-Corners-{s}.npz')['public']
    if split=='test':
        a=np.load(T/f'reports/codes_{s}.npz')
        np.testing.assert_allclose(ref[:,23],a['budget']/50,atol=1.2e-7)
        return (*layout(a['goals'],a['hazards']),t.tensor(ref))
    stream=1 if split=='train' else 2
    a=np.load(T/f'out/student{s}/posterior_maps.npz')
    g,h=a[split+'_goals'],a[split+'_hazards']
    n=len(g)
    cfg=json.loads((R.parents[0]/'experiment_c/config.json').read_text())['cfg']
    # Same public budgets as controlled.design. Reproduce and check the input maps.
    rg=np.random.default_rng([7820000+100*s+stream,0,n])
    np.testing.assert_allclose(rg.uniform(*cfg['train_range'],(n,2)).astype('f'),g[:,0])
    rg.random((n,4))
    if cfg.get('balanced_pairs'):rg.permutation(n)
    budget=rg.uniform(10,50,n).astype('f')/50
    public=np.tile(ref[0],(n,1))
    public[:,23:25]=budget[:,None]
    return (*layout(g,h), t.tensor(headings(public,np.arange(16)*np.pi/8)).transpose(0,1))
def expand(o):return o[...,None,:].expand(*o.shape[:-1],4,26)
def sep(y):
    return (y[...,J,:]-y[...,K,:]).square().mean(-1)
def scale(d):return d/d.mean().clamp_min(1e-7)
def output(model,c,o):
    z=model.enc(c)
    return model.decode(expand(o),z[:,None].expand(-1,o.shape[1],-1,-1))
def path(s,arm):return SAVE/f'{arm}-{s}.pt'
def train(s):
    SAVE.mkdir(exist_ok=True,parents=True)
    target=original(s)
    c,_,o=maps(s,'train')
    vc,_,vo=maps(s,'val')
    tc,_,to=maps(s,'test')
    assert len(t.unique(t.cat([c,vc,tc])[:,0],dim=0))==len(c)+len(vc)+len(tc)
    y,v,_=output(target,c,o)
    vy,vv,_=output(target,vc,vo)
    z=target.enc(tc)
    np.testing.assert_allclose(z.numpy(),np.load(T/f'reports/codes_{s}.npz')['code'],atol=2e-5)
    np.testing.assert_allclose(target.decode(expand(to),z)[0].numpy(),np.load(D/f'E44-Corners-{s}.npz')['oracle'],atol=2e-5)
    mu,std=v.mean(),v.std().clamp_min(1e-5)
    v=(v-mu)/std
    vv=(vv-mu)/std
    dy=sep(y)
    multi=dy.mean(1)
    cv=sep(v.unsqueeze(-1)).mean(1)
    single=dy[t.arange(len(c)),t.randint(16,(len(c),),generator=t.Generator().manual_seed(780+s))]
    for arm in ARMS:
        dst=path(s,arm)
        if dst.exists():continue
        t.manual_seed(4600+s)
        m=Model()
        opt=t.optim.Adam(m.parameters(),lr=.001)
        rows=[]
        if arm=='Original':
            m=target
        for step in range(1,1201 if arm!='Original' else 1):
            i=t.randint(len(c),(64,))
            j=t.randint(16,(64,))
            code=m.enc(c[i])
            act,est,u=m.decode(expand(o[i,j]),code)
            bc=F.mse_loss(act,y[i,j])
            cost=F.mse_loss(est,v[i,j])
            if arm=='BC':
                metric=t.tensor(0.)
            else:
                d=scale(sep(u if arm=='Local' else code))
                lab={'Single':scale(single[i]),'Multi':scale(multi[i]),
                     'Cost':.5*(scale(multi[i])+scale(cv[i])),'Local':scale(dy[i,j])}[arm]
                metric=F.mse_loss(d,lab)
            loss=bc+.1*cost+.1*metric
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step%100==0:
                with t.no_grad():
                    a,b,_=output(m,vc,vo)
                    rows.append([step,bc.item(),cost.item(),metric.item(),F.mse_loss(a,vy).item(),F.mse_loss(b,vv).item()])
        assert np.isfinite(rows).all()
        tmp=dst.with_suffix('.tmp')
        t.save(dict(model=m.state_dict(),mu=mu,std=std,trace=rows),tmp)
        tmp.replace(dst)
        message(s,arm,rows[-1:])
if __name__=='__main__':
    t.set_num_threads(1)
    train(int(sys.argv[1]))
