"""Descriptive post hoc readout only. No fitting or simulator calls."""
from screen_spec import peaks,sha
from e69_specs import *
from actor_transfer import sources,serialization
from e30_train import dataset,T,restored
from e49_eval import net,samples,decode,jax,j
from common import write,note
import numpy as np,json,sys
D=REPO/'research/evidence/20261220_adaptation'
net.configure_paper_model()
d,split,_=dataset()
x=d['frames'][split['val']]
idx=np.where((x[:,:,25]==0)&d['valid'][split['val']].astype(bool))[1].reshape(82,20)
obs=x[np.arange(82)[:,None],idx,:26]
assert np.array_equal(np.rint(x[np.arange(82)[:,None],idx,26]*20),np.tile(np.arange(20), (82,1)))
for s in ([int(sys.argv[1])] if len(sys.argv)>1 else SEEDS):
 for a in KINDS:
    t,m=sources('E66',s,KINDS[a])
    teacher=restored(t)['actor']
    est=restored(m)
    cfg=T.TaskSettings(**json.loads((t.parent/'fit.json').read_text())['settings'])
    stats=est['stats']
    @jax.jit
    def features(fr,ix):
        v=net.sequence(est['params']['encoder'],est['spectral'],stats['norm'],fr)
        return v[j.arange(len(fr))[:,None],ix]
    h=j.concatenate([features(x[i:i+2],idx[i:i+2]) for i in range(0,len(x),2)])
    @jax.jit
    def draw(h,noise):
        z=samples(est['params'],a,h,noise,16)
        return z.reshape(len(h),32,32)*stats['z_std']+stats['z_mean']
    @jax.jit
    def act(w,o,z):
        return j.tanh(T.action_from_code({'actor':w},j.repeat(o,32,0),z.reshape(-1,32),cfg)[0]).reshape(len(o),32,-1)
    z=np.stack([draw(h[:,i],jax.random.normal(jax.random.PRNGKey(2026122469+i),(82,32,32))) for i in range(20)],1)
    if len(sys.argv)>1:
        assert jax.default_backend()=='gpu'
        orig=np.load(D/f'probe-{s}-{a}.npz')['z0']
        err=np.abs(orig-np.clip(z[...,0],-1,1))
        note(s,a,float(err.max()),float(err.mean()))
        assert err.mean()<.001
        write(D/f'unclipped-{s}-{a}.npz',raw=z)
        continue
    z=np.clip(z,-1,1)
    record={'z0':z[...,0],'zenergy':2*z.var(2,ddof=1).sum(-1)}
    for arm in ARMS:
        f=folder(s,a)/(arm+'.msgpack')
        info=json.loads(f.with_suffix('.json').read_text())
        assert sha(f)==info['sha'] and sha(t)==info['teacher'] and sha(m)==info['student']
        w=serialization.from_bytes(teacher,f.read_bytes())
        action=np.stack([act(w,obs[:,i],z[:,i]) for i in range(20)],1)
        assert np.isfinite(action).all()
        record[arm]=action
    write(D/f'probe-{s}-{a}.npz',**record)
    note(s,a,'complete')
