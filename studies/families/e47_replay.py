"""Recreate the first action from the E46 PyTorch artifacts outside the JAX evaluation."""
from e46 import Model,layout,path,SAVE,t,nn,mlp,headings
from e47_report import raw,KEYS,D,EVAL,sha
import numpy as np
def initial_poses():
    yaw=[]
    for es in EVAL:
        for split in [0,1]:
            rng=np.random.default_rng([es,split,9003])
            # Consume exactly the position and angle random variables in make_worlds.
            from maps import sample_hazards
            rg=np.random.default_rng([es,split,32])
            low,high=(.94,1.16) if split else (.55,.88)
            xy=rg.uniform(low,high,(32,2)).astype('f')
            g=xy[:,None]*np.array([[1,1],[1,-1],[-1,1],[-1,-1]],'f')
            sample_hazards(g,rng)
            rng.uniform(size=(19,32))
            rng.uniform(-np.pi,np.pi,(19,32))
            yaw.extend(rng.uniform(-np.pi,np.pi,(20,32))[0].astype('f'))
    return np.array(yaw)
@t.no_grad()
def replay(a,s,yaw):
    data=np.load(raw(a,s))
    c,x=layout(data['goals'],data['hazards'])
    net=Model()
    net.load_state_dict(t.load(path(s,a),map_location='cpu',weights_only=True)['model'])
    z=net.enc(c)
    ref=np.load(D/f'E44-Corners-{s}.npz')['public'][:1]
    public=headings(ref,-yaw)[:,0]
    public[:,23:25]=data['budget'][:,None]/50
    rng=np.random.default_rng([2026124747,0])
    eps=t.tensor(rng.standard_normal((320,15,32),dtype='f')[:,-1])
    pick=rng.gumbel(size=(320,15,4)).astype('f')[:,-1].argmax(-1)
    tokens=[z,z[np.arange(320),pick][:,None].expand_as(z)]
    x=t.cat([x,t.ones((320,4))],1)
    for m in ('Point','Gaussian','FM'):
        f=SAVE/f'E46-{a}-{m}-{s}.pt'
        p=t.load(f,map_location='cpu',weights_only=True)
        head=mlp(55 if m=='FM' else 22,128,64 if m=='Gaussian' else 32,nn.SiLU)
        head.load_state_dict(p['head'])
        if m=='FM':
            u=eps
            for i in range(16):u=u+head(t.cat([x,u,t.full((320,1),i/16)],-1))/16
        elif m=='Gaussian':
            mu,ls=head(x).chunk(2,-1)
            u=mu+eps*ls.clamp(-5,2).exp()
        else:u=head(x)
        tokens.append((u*p['std']+p['mean']).clip(-1,1)[:,None].expand_as(z))
    y=net.actor(t.cat([t.tensor(public)[None,:,None].expand(5,320,4,-1),t.stack(tokens)],-1))
    err=np.max(abs(y.numpy()-data['first'][...,0,:]),axis=(1,2,3))
    print(a,s,err,flush=True)
    assert err.max()<.0003
if __name__=='__main__':
    import sys
    sys.path.insert(0,str(D.parents[1]/'dark_transfer_1217'))
    t.set_num_threads(1)
    yaw=initial_poses()
    for key in KEYS:
        if raw(*key).exists():replay(*key,yaw)
