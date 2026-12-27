"""Exploratory initial code distributions and same-mean stress tests."""
from e44_cont import *
from scipy.signal import find_peaks

def check(task,s):
    tr,root,data,split=paths(task,s)
    cfg=T.TaskSettings(**read(tr/'fit.json')['settings'])
    ctrl=restored(tr/'policy.msgpack')
    with np.load(data) as d:layout=d['layout']
    if task in ('Car','Goal'):layout[:,1:]=0
    z=np.array(T.encode_context(ctrl,j.asarray(layout.reshape(len(layout),-1)/1.5),cfg),float)
    u,v,_=np.linalg.svd(z-z.mean(0),full_matrices=False)
    points=u[:,:2]*np.sqrt(len(z))
    peaks=[]
    x=np.linspace(-5,5,601)
    for h in [.2,.35]:
        curves=np.exp(-.5*((x[:,None,None]-points)/h)**2).mean(1)
        peaks.append([len(find_peaks(curve,prominence=.10*curve.max())[0]) for curve in curves.T])
    with np.load(D/f'E44-{task}-{s}.npz') as a:
        obs=a['public'][:,0]
        np.testing.assert_allclose(z[a['index']],a['true'],atol=2.e-5)
    def act(o):
        return j.tanh(T.action_from_code(ctrl,j.broadcast_to(o,(len(z),len(o))),j.asarray(z),cfg)[0])
    # Null directions of the mass and first moment constraints. Nonnegative pairs.
    actions=np.asarray(jax.vmap(act)(obs),float)
    mat=np.c_[np.ones(len(z)),z]
    residual=actions-mat@np.linalg.lstsq(mat,actions.transpose(1,0,2).reshape(len(z),-1),rcond=1e-12)[0].reshape(mat.shape[1],len(obs),-1).transpose(1,0,2)
    col=np.argmax((residual**2).sum(1),axis=1)
    delta=residual[np.arange(len(obs)),:,col]
    p=np.maximum(delta,0)
    q=np.maximum(-delta,0)
    p/=p.sum(1,keepdims=True)
    q/=q.sum(1,keepdims=True)
    err=abs((p-q)@z).max()
    assert err<1e-7
    diff=np.linalg.norm(np.einsum('bi,bia->ba',p-q,actions),axis=-1)
    write(D/f'E44-Prior{task}-{s}.npz',z=z,peaks=np.array(peaks),pc_ratio=v[:2]**2/(v**2).sum(),p=p,q=q,residual=err,delta=diff)
    note(task,s,len(z),peaks,err,diff.mean())
for t in ('Goal','Full','Raw','darkpoint','Car'):
    for s in range(42,47 if t=='Goal' else 45):check(t,s)
