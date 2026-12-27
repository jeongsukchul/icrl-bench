"""Offline scale and standardized residual fits. Original E46 Point remains frozen."""
from e46 import t,nn,mlp,original,layout,store,T,message
from e46_fit import batch,loss
from e48_specs import *
import sys,hashlib,numpy as np
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def fit(s):
    dst=fitted(s)
    if dst.exists():return
    file=T/f'out/student{s}/posterior_maps.npz'
    bank=np.load(file)
    p=dict(np.load(frozen(s)))
    point=mlp(22,128,32,nn.SiLU).requires_grad_(False)
    for j in range(3):
        point[2*j].weight.copy_(t.tensor(p[f'Point{j}w'].T))
        point[2*j].bias.copy_(t.tensor(p[f'Point{j}b']))
    base=original(s)
    mu,sd=t.tensor(p['mean']),t.tensor(p['std'])
    t.testing.assert_close((point(t.tensor(p['x']))*sd+mu).clip(-1,1),t.tensor(p['Pointref']))
    def data(part):
        c,x=layout(bank[part+'_goals'],bank[part+'_hazards'])
        return x,(base.enc(c)-mu)/sd
    train,val=data('train'),data('val')
    assert len(train[0])==1024 and len(val[0])==256
    assert len(t.unique(t.cat((train[0],val[0])),dim=0))==1280
    result=dict(frozen=sha(frozen(s)),bank=sha(file),seed=s)
    def sigma(x):return scale(x).clip(np.log(.05),np.log(2.)).exp()
    for name in ['Scale','Residual']:
        t.manual_seed((48000 if name=='Scale' else 46000)+s)
        model=mlp(22 if name=='Scale' else 55,128,1 if name=='Scale' else 32,nn.SiLU)
        if name=='Scale':scale=model
        opt=t.optim.Adam(model.parameters(),lr=.001)
        def cost(samples):
            x,y,w,time=samples
            e=y-point(x)
            a=sigma(x)
            if name=='Scale':return (.5*(e/a).square()+a.log()).mean()
            return loss(model,'FM',(x,e/a,w,time))
        rng=t.Generator().manual_seed((480000 if name=='Scale' else 460000)+s)
        vb=batch(val,t.Generator().manual_seed(52000+s),2048)
        trace=[]
        for step in range(1,1601):
            v=cost(batch(train,rng,256))
            opt.zero_grad(set_to_none=True)
            v.backward()
            opt.step()
            if step%100==0:
                with t.no_grad():trace.append([step,v.item(),cost(vb).item()])
        assert np.isfinite(trace).all()
        model.requires_grad_(False)
        for j in range(3):
            result[f'{name}{j}w']=model[j*2].weight.numpy().T
            result[f'{name}{j}b']=model[j*2].bias.numpy()
        result[name+'trace']=np.array(trace)
        message(s,name,trace[-1])
    x,w=t.tensor(p['x']),t.tensor(p['w'])
    r=w
    for j in range(16):r=r+model(t.cat((x,r,t.full_like(w[:,:1],j/16)),1))/16
    result['s_ref']=sigma(x).numpy()
    result['z_ref']=((point(x)+sigma(x)*r)*sd+mu).clip(-1,1).numpy()
    store(dst,**result)
if __name__=='__main__':
    t.set_num_threads(1)
    fit(int(sys.argv[1]))
