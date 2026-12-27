"""Post hoc replay of E47 Original's logged noise indices, no additional draws."""
from e47_posthoc import read,store,SEEDS,B
from e46 import t,layout,nn
import hashlib,numpy as np

@t.no_grad()
def run():
    t.set_num_threads(1)
    noise=t.from_numpy(np.stack([np.random.default_rng([2026124747,k]).standard_normal((320,15,32),dtype='f') for k in range(20)]))
    rows=[]
    for s in SEEDS:
        d=read('Original',s)
        file=B/f'models/E47/Original-{s}.npz'
        with np.load(B/f'raw/E47-Original-{s}.npz') as f:
            assert f['weights']==hashlib.sha256(file.read_bytes()).hexdigest()
        p=dict(np.load(file))
        def head(key,nonlinear):
            def forward(u):
                for layer in range(3):
                    name=key+str(layer)
                    u=u@t.tensor(p[name+'w'])+t.tensor(p[name+'b'])
                    if layer<2:u=nonlinear(u)
                return u
            return forward
        c,x=layout(d['goals'],d['hazards'])
        enc=head('enc',nn.ELU())
        np.testing.assert_allclose(enc(t.tensor(p['c'])).tanh().numpy(),p['z'],atol=1e-5)
        y=enc(c).tanh()
        pre=d['stats'][3:5,...,4].astype(int)+1
        sel=((pre&(pre-1))==0).all(0)
        assert np.array_equal(np.broadcast_to(1<<np.arange(4)[None,:,None],sel.shape)[sel],pre[0][sel])
        i,j,k=np.nonzero(sel)
        loc=t.cat((x[i],t.eye(4)[j]),-1)
        noise0=noise[k,i,(1<<j)-1]
        for name in ['Gaussian','FM']:
            model=head(name,nn.SiLU())
            inputs=t.cat([t.tensor(p['x']),loc])
            init=t.cat([t.tensor(p['w']),noise0])
            if name=='FM':
                u=init
                for q in range(16):u=u+model(t.cat([inputs,u,t.full((len(init),1),q/16)],-1))/16
            else:
                mu,log=model(inputs).chunk(2,-1)
                u=mu+init*log.clamp(-5,2).exp()
            z=(u*t.tensor(p['std'])+t.tensor(p['mean'])).clip(-1,1)
            np.testing.assert_allclose(z[:len(p['x'])].numpy(),p[name+'ref'],atol=1e-5)
            z=z[len(p['x']):]
            delta=np.zeros((*sel.shape,32))
            delta[i,j,k]=(z-y[i,j]).numpy()
            n=sel.sum(-1)
            m=delta.sum(2)/np.maximum(n[...,None],1)
            sq=(delta**2).mean(-1).sum(2)
            center=(m**2).mean(-1)*n
            spread=(((delta-m[:,:,None])**2).mean(-1)*sel).sum(2)
            np.testing.assert_allclose(center+spread,sq,atol=1e-10)
            for side,sp in enumerate(['ID','OOD']):
                for mincount in (1,5,10):
                    mask=(np.arange(320)[:,None]//32%2==side)&(n>=mincount)
                    cnt=n[mask].sum()
                    mse,err,var=[v[mask].sum()/cnt for v in (sq,center,spread)]
                    rows.append(dict(seed=s,split=sp,method=name,min_count=mincount,groups=mask.sum(),episodes=cnt,mse=mse,empirical_center_error=err,empirical_scatter=var,scatter_fraction=var/mse))
    store('spread',rows)
    for sp in ['ID','OOD']:
        for h in (1,5,10):
            for name in ('Gaussian','FM'):
                r=[a for a in rows if a['split']==sp and a['method']==name and a['min_count']==h]
                print(sp,h,name,sum(a['episodes'] for a in r),np.average([[a[k] for k in ('mse','empirical_center_error','empirical_scatter')] for a in r],axis=0,weights=[a['episodes'] for a in r]),[round(a['scatter_fraction'],3) for a in r])
if __name__=='__main__':run()
