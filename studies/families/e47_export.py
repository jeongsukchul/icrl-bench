"""Verify and freeze E46 PyTorch linear layers for batched JAX rollout."""
import hashlib
from e46 import ARMS,METHODS,path,SAVE,Model,t,mlp,nn,store,B
def export(a,s):
    d={}
    def read(p):
        d[p.stem+'_sha']=hashlib.sha256(p.read_bytes()).hexdigest()
        return t.load(p,weights_only=True,map_location='cpu')
    def weights(name,mod):
        for i in range(3):
            d[name+str(i)+'w']=mod[2*i].weight.detach().numpy().T
            d[name+str(i)+'b']=mod[2*i].bias.detach().numpy()
    model=Model().eval()
    model.load_state_dict(read(path(s,a))['model'])
    weights('enc',model.enc)
    weights('act',model.actor)
    rng=t.Generator().manual_seed(s+47)
    x,w=t.randn(64,22,generator=rng),t.randn(64,32,generator=rng)
    o=t.randn(64,26,generator=rng)
    c=t.randn(64,18,generator=rng)
    z=model.enc(c)
    d.update(x=x,w=w,o=o,c=c,z=z,expected=model.actor(t.cat([o,z],-1)))
    for i,name in enumerate(METHODS):
        data=read(SAVE/f'E46-{a}-{name}-{s}.pt')
        net=mlp(55 if i==2 else 22,128,64 if i==1 else 32,nn.SiLU)
        net.load_state_dict(data['head'])
        weights(name,net)
        if not i:d.update(mean=data['mean'],std=data['std'])
        for k in ('mean','std'):assert t.equal(data[k],d[k])
        if not i:y=net(x)
        elif i==1:
            mu,ls=net(x).chunk(2,-1)
            y=mu+w*ls.clamp(-5,2).exp()
        else:
            y=w
            for k in range(16):y=y+net(t.cat([x,y,t.full((64,1),k/16)],-1))/16
        d[name+'ref']=(y*d['std']+d['mean']).clamp(-1,1)
    store(B/'models/E47'/f'{a}-{s}.npz',**d)
if __name__=='__main__':
    t.set_num_threads(1)
    with t.no_grad():
        for seed in range(42,45):
            for a in ARMS:export(a,seed)
            print('exported',seed,flush=True)
