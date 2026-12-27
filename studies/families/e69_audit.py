"""Read-only CPU crosscheck of cached vs full-history encoder on E49 validation trials."""
import numpy as np
import json
from e69_specs import *
from e30_train import INPUT,ARCHIVE
from actor_transfer import sources
from e49_eval import samples,net,restored,jax,j
import paired

assert samples is paired.samples
assert jax.default_backend()=='cpu'
net.configure_paper_model()
ids=json.loads((INPUT/'split.json').read_text())['val'][:2]
with np.load(ARCHIVE) as pack:
    x=pack['frames'][ids]
    starts=(x[:,:,25]==0)&pack['valid'][ids].astype(bool)
    assert (starts.sum(1)==K).all()
    print('archive layout dtype',pack['layout'].dtype)
for name in ['e68_eval','e50_eval','e49_eval','actor_transfer','paired','e69_train','e69_specs']:
    print(name,digest(REPO/f'studies/families/{name}.py'))

@jax.jit
def check(params,x):
    args=params['params']['encoder'],params['spectral'],params['stats']['norm']
    def step(cache,t):
        h,cache=net.cached_sequence(*args,x[:,t],cache,t)
        return cache,h
    y=jax.lax.scan(step,net.init_cache(len(x),K*H+1),j.arange(K*H))[1].swapaxes(0,1)
    return j.abs(y-net.sequence(*args,x)).max(-1)

for s in SEEDS:
    for a,kind in KINDS.items():
        assert a==kind.lower()
        t,m=sources('E66',s,kind)
        err=np.asarray(check(restored(m),j.asarray(x)))[starts]
        print(s,a,digest(t),digest(m),'n',len(err),'max_abs',err.max())
        assert err.max()<2e-4
