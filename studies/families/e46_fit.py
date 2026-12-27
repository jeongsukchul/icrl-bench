"""Fit posterior heads with common masks and noise. Score individual draws."""
from e46 import ARMS,METHODS,D,K,J,MASK,SAVE,t,nn,mlp,Model,original,path,maps,paired,store,message
import numpy as np
import sys

def batch(data,rng,n):
    x,y=data
    i=t.randint(len(x),(n,),generator=rng)
    mask=MASK[t.randint(15,(n,),generator=rng)]
    j=t.rand((n,4),generator=rng).masked_fill(~mask,-1.).argmax(1)
    return t.cat([x[i],mask.float()],1),y[i,j],t.randn(n,32,generator=rng),t.rand(n,1,generator=rng)

def loss(head,method,b):
    x,y,w,time=b
    if method=='Point':return (head(x)-y).square().mean()
    if method=='Gaussian':
        mu,log=head(x).chunk(2,-1)
        log=log.clamp(-5,2)
        return (.5*((y-mu)*(-log).exp()).square()+log).mean()
    vel=head(t.cat([x,(1-time)*w+time*y,time],-1))
    return (vel-y+w).square().mean()

def train_head(s,method,train,val):
    t.manual_seed(46000+s)
    head=mlp(55 if method=='FM' else 22,128,64 if method=='Gaussian' else 32,nn.SiLU)
    opt=t.optim.Adam(head.parameters(),lr=.001)
    rng=t.Generator().manual_seed(460000+s)
    vb=batch(val,t.Generator().manual_seed(s+52000),2048)
    trace=[]
    for step in range(1,1601):
        v=loss(head,method,batch(train,rng,256))
        opt.zero_grad(set_to_none=True)
        v.backward()
        opt.step()
        if step%100==0:
            with t.no_grad():trace.append([step,v.item(),loss(head,method,vb).item()])
    assert np.isfinite(trace).all()
    return head.eval(),trace

@t.no_grad()
def evaluate(s,arm,m,ck,tc,tx,obs,head,method,mean,std):
    target=original(s)
    true,cv,_=target.decode(obs[:,None].expand(-1,4,-1),target.enc(tc))
    base=m.enc(tc)
    act,c,_=m.decode(obs[:,None].expand(-1,4,-1),base)
    if arm!='Original':c=c*ck['std']+ck['mu']
    v_error=((c-cv)/ck['std']).square().mean(1)
    actor_error=(act-true).square().mean((1,2))
    pairs=t.stack([J,K],1)
    x=t.cat([tx[:,None].expand(-1,6,-1),nn.functional.one_hot(pairs,4).sum(1).expand(len(tx),6,4).float()],-1)
    x=x.flatten(0,1)
    public=obs.repeat_interleave(6,0)
    rng=t.Generator().manual_seed(s+2026122446)
    noise=t.randn(len(x),128,32,generator=rng)
    draws=[]
    for i in range(0,len(x),64):
        w=noise[i:i+64]
        xx=x[i:i+64,None,:].expand(-1,128,-1)
        if method=='Point':
            z=head(xx[:,0])[:,None,:].expand_as(w)
        elif method=='Gaussian':
            mu,log=head(xx[:,0]).chunk(2,-1)
            z=mu[:,None]+w*log.clamp(-5,2)[:,None].exp()
        else:
            z=w
            for k in range(16):
                z=z+head(t.cat([xx,z,t.full_like(w[...,:1],k/16)],-1))/16
        z=(z*std+mean).clamp(-1,1)
        o=public[i:i+64,None].expand(-1,128,-1)
        draws.append(m.actor(t.cat([o,z],-1)))
    draws=t.cat(draws).reshape(len(tc),6,128,2).numpy()
    truth=true[:,pairs].numpy()
    score,nearest=paired(draws.astype(float),truth.astype(float))
    return dict(score=score,nearest=nearest,draws=draws,truth=truth,actor_mse=actor_error.numpy(),cost_mse=v_error.numpy())

def run(s):
    c,x,_=maps(s,'train')
    vc,vx,_=maps(s,'val')
    test=maps(s,'test')
    for arm in ARMS:
        ck=t.load(path(s,arm),map_location='cpu',weights_only=True)
        m=Model().eval().requires_grad_(False)
        m.load_state_dict(ck['model'])
        z=m.enc(c)
        mean,std=z.mean((0,1)),z.std((0,1)).clamp_min(.05)
        train=x,(z-mean)/std
        val=vx,(m.enc(vc)-mean)/std
        for method in METHODS:
            name=f'E46-{arm}-{method}-{s}'
            dst=D/(name+'.npz')
            if dst.exists():continue
            head,log=train_head(s,method,train,val)
            result=evaluate(s,arm,m,ck,*test,head,method,mean,std)
            assert all(np.isfinite(v).all() for v in result.values())
            t.save(dict(head=head.state_dict(),mean=mean,std=std),SAVE/(name+'.pt'))
            store(dst,trace=np.asarray(log),teacher=np.array(ck['trace']).reshape(-1,6),**result)
            message(name,float(result['score'].mean()))
if __name__=='__main__':
    t.set_num_threads(1)
    run(int(sys.argv[1]))
