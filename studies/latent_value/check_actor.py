"""Cross-implementation check on all stored observations and original draws."""
from paths import raw, ROOT, SEEDS,SPLITS
import json
from fit import teacher
from rollout import T, net
import jax
import jax.numpy as j
import numpy as np

def compare():
    net.configure_paper_model()
    checks=[]
    for s in SEEDS['E09']:
        ctrl,cfg,digest=teacher(s)
        @jax.jit
        def act(x,z):
            return j.tanh(T.action_from_code(ctrl,x,z,cfg)[0])
        for sp in SPLITS:
            with np.load(raw('E09',s,sp)) as t:
                assert t['teacher']==digest
                ref=t['truth']
                obs=t['obs'][:,:,-5:]
                codes=t['codes'][:,:,:,-5:]
            obs=np.broadcast_to(obs,(2,)+obs.shape)
            truth=np.broadcast_to(ref[None,None,:,None,:],codes.shape)
            err=np.square(np.asarray(act(obs,truth))-np.asarray(act(obs,codes))).mean(-1)
            with np.load(raw('E09',s,sp,'scores')) as a:
                deviation=float(abs(a['values'][:,0,...,0]-err).max())
            assert deviation<1e-4,deviation
            checks.append(dict(seed=s,split=sp,rows=err.size,max_mse_difference=deviation))
    (ROOT/'checks/E09-actor.json').write_text(json.dumps(checks,indent=2))
    print(checks)
if __name__=='__main__':compare()
