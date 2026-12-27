"""Conditional action probabilities after integrating the Gumbel draws."""
import sys
import numpy as np
from paths import S,raw,save,sha
sys.path.insert(0,str(S))
import E15 as engine
from train import HEADS
import jax
import jax.numpy as j

def run(seed):
    assert jax.default_backend()=='gpu'
    folder=engine.ROOT/'out'/str(seed)
    p=jax.tree.map(lambda a:a[4],engine.read(folder/'ppo200.msgpack'))
    q=jax.tree.map(lambda a:a[1],engine.read(folder/'est.msgpack')['1'])
    cond=engine.materials()['cond']
    mu,sd=HEADS[1].apply(q,cond)
    @jax.jit
    def logits(w,t):
        x=j.concatenate([j.eye(3),j.full((3,1),t/10)],-1)
        features=j.tile(x,(len(cond),1))
        z=(mu[:,:,None,:]+w*sd[:,:,None,:]).reshape(-1,engine.P,engine.D)
        return engine.net.apply(p,features,z,j.ones(z.shape[:2],bool))[0].reshape(-1,3,6)
    for split in ['ID','OOD']:
        with np.load(raw('E17',seed,split)) as z:
            assert z['policy']==sha(folder/'ppo200.msgpack') and z['estimator']==sha(folder/'est.msgpack')
            noise=z['noise']
            if split=='ID':
                values=np.stack([[np.asarray(logits(w,t)) for t in range(5,10)] for w in noise])
                assert np.isfinite(values).all()
            else: np.testing.assert_array_equal(noise,prior)
            prior=noise
            ii=z['index'][0,:,5:]
            jj=z['order'].repeat(48,axis=0)[:,5:]
            gs=z['gumbel'][5:].transpose(1,0,2).repeat(48,axis=0)
            pred=(values[np.arange(1536)[:,None]//48,np.arange(5),ii,jj]+gs).argmax(-1)
            np.testing.assert_array_equal(pred,z['action'][0,:,5:])
    save(raw('E17',seed,'logits'),logits=values,source=sha(__file__),noise=noise)
    print('verified Gaussian action replay',seed,values.shape)
if __name__=='__main__':run(int(sys.argv[1]))
