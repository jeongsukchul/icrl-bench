from e44_cont import *
from time import sleep
grid=np.array([.50,.55,.65,.70,.8,.85,.95,1.],'f')
def augment(task,s):
    src=D/f'E44-{task}-{s}.npz'
    tr=OTHER/task/f'seed_{s}/teacher'
    info=read(tr/'fit.json')
    assert sha(tr/'policy.msgpack')==info['sha256']
    cfg=T.TaskSettings(**info['settings'])
    w=restored(tr/'policy.msgpack')
    z=np.asarray(T.encode_context(w,j.array(grid[:,None]-1),cfg))
    if task=='swimmer':
        obs=np.zeros((1,cfg.public_size),'f')
        obs[:,-3:-1]=1.
        p=np.ones((1,8))/8
    else:
        with np.load(src) as d:
            obs=d['public'].reshape(-1,cfg.public_size)
            e=d['evidence'].reshape(-1,8)
            p=(grid>=e[:,:1])&(grid<e[:,1:2])
            truth=d['layout'].ravel()
            assert np.isin(truth,grid).all()
            ii=np.searchsorted(grid,truth)
            assert p[np.arange(len(p)),ii.repeat(3)].all()
            np.testing.assert_allclose(d['true'],z[ii],atol=1e-5)
            p=p/p.sum(1,keepdims=True)
    def act(x):
        o=np.broadcast_to(obs[:,None],(*x.shape[:-1],obs.shape[-1]))
        return np.asarray(j.tanh(T.action_from_code(w,j.array(o),j.array(x),cfg)[0]))
    write(D/f'E44-Grid{task}-{s}.npz',z=z,p=p,oracle=act(np.broadcast_to(z,(len(p),*z.shape))),mean_a=act((p@z)[:,None]),grid=grid)
    note('grid',task,s)
if __name__=='__main__':
    for t in ('swimmer','ant','halfcheetah','walker2d','humanoid','hopper'):
        for s in (42,43,44):
            if (D/f'E44-Grid{t}-{s}.npz').exists():continue
            if t!='swimmer':
                for i in range(100):
                    if (D/f'E44-{t}-{s}.npz').exists():break
                    sleep(3)
                else:raise FileNotFoundError(t)
            augment(t,s)
