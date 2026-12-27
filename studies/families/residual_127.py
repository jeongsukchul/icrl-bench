"""Train two detached readers per frozen representation, on training worlds only."""
from decoder_probe import transforms
from decoder_fit import Game, teacher, Readout, optimizer, archive, rows, query_pool, key, save_model, mse
from residual_spec import *
import numpy as np, jax, jax.numpy as j, optax, sys

def run(e,s):
    check(127)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(e,s)
    _,q,_,c,_,lens=jax.device_put(archive(g))
    lens=lens-int(e==80)
    expert=teacher(g,j.asarray(g.sets['train']['world']))
    modeldir(127,s).mkdir(exist_ok=True,parents=True)
    codes=[transforms(e,s,v)[0] for v in PROBES]
    read=Readout(c.shape[-1])
    opt=optimizer()
    z=j.stack([enc(c) for enc in codes])
    def step(state,i,cs):
        ix,_=rows(cs+2000,i,len(q),lens)
        obs=query_pool(cs+2000,i,q,lens)
        truth=expert(obs,ix)
        def one(state,z):
            p,st=state
            def loss(p):
                rec,act=read.apply(p,z[ix],obs)
                return mse(rec,c[ix])+mse(act,truth)
            val,grad=jax.value_and_grad(loss)(p)
            upd,st=opt.update(grad,st,p)
            return (optax.apply_updates(p,upd),st),val
        return jax.vmap(one)(state,z)
    @jax.jit
    def block(state,a,cs):
        return jax.lax.scan(lambda carry,i:step(carry,i,cs),state,a)
    for r in (1,2):
        cs=s+1000+10000*r
        init=read.init(key(cs,22),c[:1],q[0,:1])
        state=jax.tree.map(lambda x:j.stack([x]*len(PROBES)),(init,opt.init(init)))
        logs=[[] for _ in PROBES]
        for i in range(100,4001,100):
            check(127)
            state,values=block(state,j.arange(i-100,i),cs)
            for log,x in zip(logs,np.asarray(values.mean(0))):
                assert np.isfinite(x)
                log.append({'train/updates':i,'train/loss':float(x)})
        for k,v in enumerate(PROBES):
            p=jax.tree.map(lambda x:x[k],state[0])
            m=v+'R'+str(r)
            path=modeldir(127,s)/(TASK[e]+m+'.msgpack')
            if not path.exists(): save_model(path,p,logs[k],PLAN)
            for sp in SPLITS:
                with np.load(dest(126,e,s,v+'Gaussian',sp)) as f:
                    target=f['ASTEROIDFull_context']
                pred=np.asarray(read.apply(p,codes[k](j.asarray(target)),method=read.decode))
                assert np.isfinite(pred).all()
                write(dest(127,e,s,m,sp),pred=pred,target=target,reader=cs,protocol=digest(PLAN))
        note('finished',e,s,r)
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1])%100)
