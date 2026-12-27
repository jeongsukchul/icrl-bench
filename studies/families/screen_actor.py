"""Use already cached samples to isolate input clipping and output tanh on a fixed observation."""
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
from results import csvout
s=int(sys.argv[1])
rows=[]
for a in KINDS:
    t,m=sources('E66',s,KINDS[a])
    teacher=restored(t)['actor']
    cfg=T.TaskSettings(**json.loads((t.parent/'fit.json').read_text())['settings'])
    raw=np.load(D/f'unclipped-{s}-{a}.npz')['raw']
    old=np.load(D/f'probe-{s}-{a}.npz')
    @jax.jit
    def probe(w,z):
        act=T.action_from_code({'actor':w},j.repeat(j.asarray(obs).reshape(-1,26),32,0),z.reshape(-1,32),cfg)[0]
        return act.reshape(82,20,32,-1)
    for arm in ARMS:
        f=folder(s,a)/(arm+'.msgpack')
        w=serialization.from_bytes(teacher,f.read_bytes())
        for c,z in [('raw',raw),('clip',raw.clip(-1,1))]:
            pre=np.asarray(probe(w,z))
            if c=='clip':assert np.max(abs(np.tanh(pre)-old[arm]))<.0001
            for label,p in [('pre',pre),('tanh',np.tanh(pre))]:
                rows.append(dict(seed=s,est=a,arm=arm,input=c,output=label,peak=100*peaks(p[...,0]).mean(),
                                 energy=2*p.var(2,ddof=1).sum(-1).mean()))
csvout(D/f'actor-{s}.csv',rows)
