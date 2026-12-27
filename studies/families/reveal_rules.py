"""Matching uses public data only. Index order was randomized before collection."""
import numpy as np
BASE=('DPT','ASTEROID','Gaussian','FM')
def arms(m):
    return ('Same','Both') if m in BASE[:2] else ('Same','Both','Z','Read')

def match(tokens,width=48):
    assert len(tokens)%width==0 and tokens.shape[1]==40
    partner=np.arange(len(tokens))
    for start in range(0,len(tokens),width):
        data=tokens[start:start+width,:20].reshape(width,-1)
        _,group=np.unique(data,axis=0,return_inverse=True)
        for label in np.unique(group):
            ids=start+np.flatnonzero(group==label)
            partner[ids]=np.roll(ids,-1)
    return partner,np.any(tokens[:,20:]!=tokens[partner,20:],axis=(1,2))

def metrics(z,m,world):
    use=z['diverged']
    def tv(x,y):
        def prob(k):
            v=z[k].astype(float)
            assert np.isfinite(v).all() and v.min()>=0
            np.testing.assert_allclose(v.sum(-1),1,atol=1e-6,rtol=0)
            return v/v.sum(-1,keepdims=True)
        return abs(prob(x)-prob(y)).sum(-1)/2
    values={'rate':use.astype(float)}
    for arm in arms(m)[1:]:
        values['conditional_'+arm]=(z['Same_reward']-z[arm+'_reward']).sum(-1)
        values['TV_'+arm]=tv('Same_prob',arm+'_prob')
        values['change_'+arm]=(z['Same_action']!=z[arm+'_action']).any(-1)
    if m in BASE[2:]:
        x,y,n=[z[k].astype(float) for k in ('Same_z','Z_z','noise_z')]
        true=world.reshape(-1,69).astype(float)
        values.update(distance=np.linalg.norm(x-y,axis=-1),noise_distance=np.linalg.norm(x-n,axis=-1),
                      code_gain=((y-true)**2-(x-true)**2).sum(-1),TV_noise=tv('Same_prob','noise_prob'))
    return values
