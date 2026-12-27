"""Restart a committed PPO round without changing the batches, loss or optimizer."""
from car import *

def diagnose(fn):
    def wrap(*args):
        run=fn(*args)
        def log(p,s,b,t,ids,mask,mult):
            pp,ss,loss=run(p,s,b,t,ids,mask,mult)
            if not np.isfinite(np.asarray(loss)).all():
                note('PPO nonfinite', np.asarray(loss))
                for obj in (b,t):
                    for name,value in obj._asdict().items():
                        v=np.asarray(value)
                        note(name,'invalid',np.count_nonzero(~np.isfinite(v)),'max',np.nanmax(abs(v.astype(float))))
                for k in range(len(ids)):
                    P,S,L=run(p,s,b,t,ids[k:k+1],mask[k:k+1],mult)
                    if not np.isfinite(np.asarray(L)).all() or not all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(P)):
                        note('bad update',k,'n',mask[k].sum(),'loss',np.asarray(L))
                        break
                    p,s=P,S
            return pp,ss,loss
        return log
    return wrap

if __name__=='__main__':
    m.teacher.make_epoch=diagnose(m.teacher.make_epoch)
    train(int(sys.argv[1]))
