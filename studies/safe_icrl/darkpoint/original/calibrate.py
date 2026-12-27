"""Recover the frozen estimator's outputs at actual, causal training episode starts."""
from rollout import *
def data():
    assert sha(DATA/'data.npz')==read(DATA/'fit.json')['sha256']
    ids=np.asarray(read(DATA/'split.json')['train'])
    with np.load(DATA/'data.npz') as f:
        a={k:f[k][ids] for k in ('frames','valid','evidence','layout','seeds','budget')}
    starts=a['valid']&(a['frames'][...,25]==0)
    ok=starts.sum(1)==K
    # A partially collected final task cannot supply a uniform draw over episode indices.
    idx=np.where(starts[ok])[1].reshape(-1,K)
    a={k:x[ok] for k,x in a.items()}
    np.testing.assert_allclose(a['frames'][np.arange(len(idx))[:,None],idx,26],np.broadcast_to(np.arange(K)/K,idx.shape),atol=1e-6)
    return a,ids[ok],idx

@jax.jit
def extract(model,x,e,t):
    h=net.sequence(model['params']['encoder'],model['spectral'],model['stats']['norm'],x,attention='xla')
    h=j.concatenate([h,e],-1)[j.arange(len(x))[:,None],t]
    eps=jax.random.normal(jax.random.PRNGKey(20261212),(8,32))
    z=samples(model['params'],'gaussian',h,j.broadcast_to(j.concatenate([eps,-eps]),(*h.shape[:2],16,32)),16)
    return decode(z,model['stats'])[0]

def prepare(s,a,worlds,idx):
    d=OUT/f'adapt_{s}'
    d.mkdir(exist_ok=True)
    f=d/'train_bank.npz'
    if f.is_file():return
    ctrl,model,settings,tsha,asha=checkpoints('goal',s)
    assert read(SRC/f'post/goal_s{s}/models/gaussian/fit.json')['archive_sha256']==read(DATA/'fit.json')['sha256']
    truth=np.asarray(codes(ctrl,settings,a['layout'],'goal'))
    z=[]
    for i in range(0,len(idx),8):
        ix=np.minimum(i+np.arange(8),len(idx)-1)
        value=extract(model,a['frames'][ix],a['evidence'][ix],idx[ix])
        z.append(np.asarray(value))
        if i%160==0:note('bank',s,i)
    z=np.concatenate(z)[:len(idx)]
    assert z.shape==(len(idx),K,16,32) and np.isfinite(z).all()
    np.testing.assert_allclose(np.asarray(proposal(model,j.concatenate([net.sequence(model['params']['encoder'],model['spectral'],model['stats']['norm'],j.asarray(a['frames'][:8,:1]),attention='xla')[:,0],j.asarray(a['evidence'][:8,0])],-1),j.zeros(8,dtype=j.int32))),z[:8,0,0],atol=3e-5)
    save(f,z=z,truth=truth,idx=idx,worlds=worlds,teacher=tsha,adapter=asha,**{k:a[k] for k in ('layout','seeds','budget')})
    note('saved',s,len(idx),float(np.sqrt(((z-truth[:,None,None])**2).mean())))

if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    dataset=data()
    for s in (42,43,44):prepare(s,*dataset)

