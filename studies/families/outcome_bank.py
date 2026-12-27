"""Keep executed codes separate from raw proposals and expert labels."""
import sys
import numpy as np
import jax
import jax.numpy as j
from outcome_spec import *
from prefix_model import encode,append
from control_run import Controller,features,params,Game
from reward_fit import model
from residual_129 import Retain

def execute(e,z,found,xy):
    if e==81:
        gate=jax.nn.one_hot(z[:,:3].argmax(1),3)
        return j.concatenate((gate,j.where(found,xy[:,1],z[:,3])[:,None]),1)
    return z.at[:,:2].set(j.where(found[:,None],xy,z[:,:2]))

class TraceFirst(Retain):
    attempt_trace=True
    def init(self,n):
        mem,num,last,_,found,xy=super().init(n)
        return mem,num,last,j.zeros((n,2*self.d)),found,xy
    def act(self,p,state,q,rng,ep,mode):
        mem,num,last,saved,found,xy=state
        def sample(_):
            key,_=jax.random.split(rng)
            noise=jax.random.normal(key,(len(q),1,self.d))
            z=self.est.apply(p['est'],mem,j.arange(1500)[None]<num[:,None],key,1,noise=noise)[:,0]
            code=execute(self.e,z,found&(mode!=0),xy)
            return j.concatenate((z,code),1)
        pair=jax.lax.cond(ep==last,lambda _:saved,sample,None)
        return Controller(self.e).apply(p['actor'],features(self.e,q,pair[:,self.d:])),pair

def bankpath(i,s):return modeldir(i,s)/'attempts.npz'
def collect(i,s,*,allowed_seeds=SEEDS):
    check(i)
    assert s in allowed_seeds and jax.default_backend()=='gpu' and len(jax.devices())==1
    path=bankpath(i,s)
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        assert digest(path)==path.with_suffix('.sha').read_text()
        return
    e=ENV[i]
    game=Game(e,s)
    ids=np.random.default_rng(130000+s).choice(game.ntrain,384,replace=False)
    all_rows=[]
    for h,ix in zip(HEADS,ids.reshape(3,128)):
        check(i)
        roll=game.make_roll(TraceFirst(game,h),False)
        weights=dict(model(e,s,h),actor=params(e+12,s,'Adapt'))
        r,c,y,l,z,x=roll(weights,'train',ix,20,1,130000+s)
        assert np.array_equal(r,y) and np.allclose(x[..., -1].sum(2),r)
        assert np.allclose(x[..., -3].sum(2),c) and np.isfinite(z).all()
        note('bank',i,s,h,l.sum(),x.shape)
        all_rows.append((x,z,l))
    x,z,l=(np.concatenate(v) for v in zip(*all_rows))
    assert np.isfinite(x).all() and (l>0).all() and (l<=75).all()
    write(path,x=x,z=z,length=l,index=ids,target=game.target()[ids],protocol=digest(PLAN))
    path.with_suffix('.sha').write_text(digest(path))
    note('bank verified',i,s,l.sum(),path)
if __name__=='__main__':collect(int(sys.argv[2]),int(sys.argv[1]))
