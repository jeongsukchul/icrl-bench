"""Matched pair readouts of frozen representations. Only probes are fitted."""
import sys
import numpy as np
import jax
import jax.numpy as j
import optax
from common import note, ROOT,write
from e32_queries import SIGNALS,ES,inside

READ=('xy','e','h','joint','train_swap','h_swap','e_swap','both_swap')
# Test-only swaps use the already fitted joint readout.
def context(h,e,part):
    def standardize(x):
        tr=x[part['train']].reshape(-1,x.shape[-1]).astype('d')
        z=(x-tr.mean(0))/np.maximum(tr.std(0),1e-5)
        return np.clip(z,-5,5).astype('f')/np.sqrt(x.shape[-1]/8).astype('f')
    h,e=standardize(h),standardize(e)
    perm=np.empty(len(h),dtype=int)
    for name in ('train','val','test'):
        ids=part[name]
        perm[ids]=np.roll(ids,1)
    assert np.all(perm!=np.arange(len(h)))
    hx,ex=h[perm],e[perm]
    a,b=np.zeros_like(h),np.zeros_like(e)
    pairs=[(a,b),(a,e),(h,b),(h,e),(hx,ex),(hx,e),(h,ex),(hx,ex)]
    return j.asarray(np.stack([np.concatenate(pair,-1) for pair in pairs]))

def initial():
    r=np.random.default_rng(ES+17)
    def layer(n,d):
        w=r.normal(size=(n,d)).astype('f')*np.float32(np.sqrt(2/n))
        return j.tile(j.asarray(w)[None],(5,1,1)),j.zeros((5,1,1,d))
    return layer(2+81+72,128),layer(128,64),layer(64,1)

def scores(weights,ctx,ij,x):
    # The query contains no chronology, class, reward, cost, or zone identifier.
    grid=j.linspace(-1.5,1.5,9)
    centers=j.stack(j.meshgrid(grid,grid),-1).reshape(81,2)
    rbf=j.exp(-j.square(x[:,:,None]-centers).sum(-1)/(2*.26**2))
    spatial=j.concatenate([x/1.5,rbf*2.],-1)
    z=ctx[:,ij[:,0],ij[:,1]]
    a=j.concatenate([j.broadcast_to(spatial,(len(z),*spatial.shape)),
                     j.repeat(z[:,:,None,:],2,2)],-1)
    for k,(w,b) in enumerate(weights):
        a=j.einsum('bijd,bdh->bijh',a,w)+b
        if k<2:a=jax.nn.relu(a)
    return a[:,:,0,0]-a[:,:,1,0]

opt=optax.adam(.001)
@jax.jit
def hundred(w,st,ctx,ij,xy,batches):
    def step(carry,idx):
        w,st=carry
        def loss(params):
            diff=scores(params,ctx[:5],ij[idx],xy[idx])
            return jax.nn.softplus(-diff).mean(1).sum()
        val,g=jax.value_and_grad(loss)(w)
        update,st=opt.update(g,st,w)
        return (optax.apply_updates(w,update),st),val
    return jax.lax.scan(step,(w,st),batches)

@jax.jit
def measure(w,ctx,ij,xy):
    diff=scores(w,ctx,ij,xy)
    return .5+.5*j.sign(diff),jax.nn.softplus(-diff)

def evaluate(weights,ctx,ij,xy):
    # Keep evaluation shapes constant across splits and labels.
    out=[]
    for start in range(0,len(ij),1024):
        idx=np.minimum(np.arange(start,start+1024),len(ij)-1)
        out.append(np.array(measure(weights,ctx,ij[idx],xy[idx])))
    v=np.concatenate(out,axis=2)[:,:,:len(ij)]
    assert np.isfinite(v).all()
    return v

def readout(ctx,q,xy,part):
    tr,va,te=[np.where(np.isin(q[:,0],part[s]))[0] for s in ('train','val','test')]
    ij=q[:,:2]
    # The seed is independent of the encoder. XY and evidence are shared controls.
    batches=np.random.default_rng(ES+18).choice(tr,size=(12,100,256)).astype('i')
    w=initial()
    st=opt.init(w)
    history=[]
    best=np.full(5,-np.inf)
    keep=w
    js,xs=j.asarray(ij),j.asarray(xy)
    for batch in batches:
        (w,st),loss=hundred(w,st,ctx,js,xs,batch)
        assert np.isfinite(np.array(loss)).all()
        acc=evaluate(w,ctx[:5],ij[va],xy[va])[0].mean(1)
        history.append(acc)
        keep=jax.tree.map(lambda x,y:j.where(j.asarray(acc>best).reshape((-1,)+(1,)*(x.ndim-1)),x,y),w,keep)
        best=np.maximum(best,acc)
    full=jax.tree.map(lambda x:x[j.array([0,1,2,3,4,3,3,3])],keep)
    pred=evaluate(full,ctx,ij[te],xy[te])[0]
    return pred,np.array(history),te

def concord(maps,xy,ids,kind):
    ys=[]
    for i in range(0,len(ids),512):
        k=ids[i:i+512]
        hits=inside(maps[k[:,0],k[:,1]],xy[i:i+512],kind)
        p,n=hits.mean(-1).T
        ys.append(np.array([1-p,n,((1-p)+n)/2,.5+.5*np.sign(p-n),(hits[:,0]&~hits[:,1]).mean(-1)]))
    return np.concatenate(ys,1).astype('f')

def diagnose(s):
    assert jax.default_backend()=='gpu'
    with np.load(ROOT/f'tmp/E32-{s}-features.npz') as pack:
        info=dict(pack)
    tid=info['test']
    lut=np.full(812,-1,int)
    lut[tid]=np.arange(len(tid))
    out={'seed':s,'test':tid,'metrics':np.array(READ+('miss','false_alarm','balanced_error','ranking','both_correct',
            'other_miss','other_false_alarm','other_error','other_ranking','other_correct'))}
    for tag in ('G','F'):
        ctx=context(info[tag+'_h'],info['e'],info)
        maps=info[tag+'_maps']
        out[tag+'_sha']=info[tag+'_sha']
        for name in SIGNALS:
            q,xy=info[name+'_q'],info[name+'_xy']
            pred,validation,te=readout(ctx,q,xy,info)
            q,xy=q[te],xy[te]
            ii=np.stack([lut[q[:,0]],q[:,1]],1)
            assert (ii[:,0]>=0).all()
            out[name+'_q']=q
            out[name+'_xy']=xy
            other=concord(np.roll(maps,1,axis=0),xy,ii,name)
            same=concord(maps,xy,ii,name)
            out[tag+'_'+name]=np.vstack([pred,same,other])
            out[tag+'_'+name+'_validation']=validation
            note(s,tag,name,len(te),'test pairs complete')
    for name in SIGNALS:
        np.testing.assert_array_equal(out['G_'+name][:2],out['F_'+name][:2])
    write(ROOT/f'raw/E32-{s}.npz',**out)
    note(s,'diagnostic verified')

if __name__=='__main__':diagnose(int(sys.argv[1]))
