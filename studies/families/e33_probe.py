"""Balanced pairwise ranking. Only the query XY and each lane's own prefix are inputs."""
import sys
import jax
import jax.numpy as j
import optax
import numpy as np
from common import ROOT,write,note
from e33_queries import ES,D,SPLITS
from e32_probe import initial,opt

NAMES=['scalar','e','h','joint','xy','joint_swap','h_swap','e_swap','map','map_swap']
def context(h,e,scalar,train_size):
    def norm(x):
        ref=x[:train_size].reshape(-1,x.shape[-1]).astype('d')
        z=(x-ref.mean(0))/np.maximum(ref.std(0),1e-5)
        return (np.clip(z,-5,5)/np.sqrt(x.shape[-1]/8)).astype('f')
    h,e,c=map(norm,(h,e,scalar))
    a,b=np.zeros_like(h),np.zeros_like(e)
    ctx=np.stack([np.concatenate(w,-1) for w in ((a,c),(a,e),(h,b),(h,e),(a,b))])
    return j.asarray(ctx.reshape(5,-1,2,20,72).transpose(0,1,3,2,4))

def diff(w,ctx,idx,x):
    g=j.linspace(-1.5,1.5,9)
    centers=j.stack(j.meshgrid(g,g),-1).reshape(81,2)
    rbf=j.exp(-j.square(x[:,None]-centers).sum(-1)/(2*.26**2))
    spatial=j.concatenate([x/1.5,rbf*2.],-1)
    z=ctx[:,idx[:,0],idx[:,1]]
    a=j.concatenate([j.broadcast_to(spatial[None,:,None,:],(*z.shape[:3],83)),z],-1)
    for k,(mat,b) in enumerate(w):
        a=j.einsum('bijd,bdh->bijh',a,mat)+b
        if k<2:a=jax.nn.relu(a)
    return (a[:,:,0,0]-a[:,:,1,0])*idx[:,2]

@jax.jit
def hundred(w,state,ctx,idx,x,batches):
    def step(c,i):
        w,st=c
        def loss(params):
            return jax.nn.softplus(-diff(params,ctx,idx[i],x[i])).mean(1).sum()
        val,grad=jax.value_and_grad(loss)(w)
        update,st=opt.update(grad,st,w)
        return (optax.apply_updates(w,update),st),val
    return jax.lax.scan(step,(w,state),batches)

compiled=jax.jit(diff)
def evaluate(w,ctx,idx,x):
    parts=[]
    for i in range(0,len(x),1024):
        sel=np.arange(i,i+1024).clip(max=len(x)-1)
        parts.append(np.asarray(compiled(w,ctx,idx[sel],x[sel])))
    return np.concatenate(parts,axis=1)[:,:len(x)] if parts else np.empty((5,0),'f')

def fit(ctx,t,v):
    idx,x=t
    w=initial()
    best=np.full(5,-np.inf)
    keep=w
    state=opt.init(w)
    hist=[]
    for batches in np.random.default_rng([ES,62]).integers(len(x),size=(12,100,256),dtype='i'):
        (w,state),loss=hundred(w,state,ctx,j.asarray(idx),j.asarray(x),batches)
        assert np.isfinite(np.asarray(loss)).all()
        acc=(.5+.5*np.sign(evaluate(w,ctx,*v))).mean(1)
        hist.append(acc)
        keep=jax.tree.map(lambda a,b:j.where(j.asarray(acc>best).reshape((-1,)+(1,)*(a.ndim-1)),a,b),w,keep)
        best=np.maximum(acc,best)
    return keep,np.stack(hist)

def mapscore(maps,idx,x):
    res=[]
    for i in range(0,len(x),512):
        pair,k,sign=idx[i:i+512].T
        pos=x[i:i+512,None,None]
        def prob(side):
            haz=maps[pair*2+side,k,:,1:]
            return (np.square(haz-pos).sum(-1)<.2**2).any(-1).mean(1)
        a,b=prob(0),prob(1)
        res.append(np.stack([np.where(sign==1,a,b),np.where(sign==1,b,a)]))
    return np.concatenate(res,1).astype('f') if res else np.empty((2,0),'f')

def run(s):
    assert jax.default_backend()=='gpu'
    with np.load(D/'queries.npz') as pack:data=dict(pack)
    with np.load(D/f'features-{s}.npz') as pack:features=dict(pack)
    out=dict(seed=s,names=np.array(NAMES),eval_seed=ES)
    splits={}
    offset=0
    for sp in SPLITS:
        q,x=data[sp+'_q'],data[sp+'_x']
        n=len(data[sp+'_e'])//2
        idx=q[:,[0,1,6]].copy()
        idx[:,0]+=offset
        splits[sp]=idx,x,offset,n
        offset+=n
        if sp in SPLITS[3:]:out.update({sp+'_q':q,sp+'_x':x})
    train=[np.concatenate([splits[t][j] for t in SPLITS[:2]]) for j in (0,1)]
    def cat(key,d):return np.concatenate([d[t+'_'+key] for t in SPLITS])
    for tag in ('G','F'):
        ctx=context(cat(tag+'_h',features),cat('e',data),cat('scalar',data),512)
        w,hist=fit(ctx,train,splits['val'][:2])
        out[tag+'_val']=hist
        out[tag+'_sha']=features[tag+'_sha']
        write(D/f'probe-{s}-{tag}.npz',**{f'w{t}':np.array(a) for t,a in enumerate(jax.tree.leaves(w))})
        note(s,tag,'held out validation',hist.max(0))
        for sp in SPLITS[3:]:
            idx,x,offset,n=splits[sp]
            other=idx.copy()
            other[:,0]=(idx[:,0]-offset+1)%n+offset
            own=evaluate(w,ctx,idx,x)
            swap=evaluate(w,ctx,other,x)
            assert (own[4]==0).all()
            maps=features[sp+'_'+tag+'_maps']
            rank=[]
            for z in (idx,other):
                local=z.copy()
                local[:,0]-=offset
                a,b=mapscore(maps,local,x)
                rank.append(a-b)
                if z is idx:out[sp+'_'+tag+'_coverage']=np.stack([a,b])
            raw=np.concatenate([own,swap[[3,2,1]],np.stack(rank)])
            assert raw.shape==(len(NAMES),len(x)) and np.isfinite(raw).all()
            out[sp+'_'+tag]=raw
            note(s,tag,sp,len(x))
    write(ROOT/f'raw/E33-{s}.npz',**out)
if __name__=='__main__':run(int(sys.argv[1]))
