"""CPU checks for the decision boundaries and public evidence pathway."""
import jax
import jax.numpy as j
import numpy as np

from history_prior import HEADS, Prior, SOURCE_PLAN, modeldir
from prefix_run import load_model
from partial_agent import Partial
from prior_report import verdict


def test_thresholds():
    ok = (.5, .01, .7, [.1, .5, .9])
    assert verdict(ok, True) == 'P1 review candidate'
    assert verdict(ok, False).startswith('expansion stopped')
    assert verdict((.3, -.1, .49, [.3]*3), True).startswith('expansion stopped')
    assert verdict((.3, -.1, .5, [.3]*3), True) == 'on hold'
    assert verdict((.5, 0, .7, [.5]*3), True) == 'on hold'
    assert verdict((.6, .4, .8, [0,.8,1.]), True) == 'on hold'


def test_empty_prefix():
    assert jax.default_backend() == 'cpu'
    key = jax.random.PRNGKey(32)
    for src,d,width in ((137,4,14),(138,18,34)):
        past = jax.random.normal(key,(3,9,width))
        valid = j.ones((3,9),bool)
        v = jax.random.uniform(key,(3,d),minval=-.9,maxval=.9)
        mask = j.arange(d)[None,:] < j.array([0,2,d])[:,None]
        data = (past,valid,v,mask)
        empty = (j.zeros_like(past),j.zeros_like(valid),v,mask)
        for head in HEADS:
            est = Partial(head,d,False)
            weights = load_model(modeldir(src,42)/('Fit'+head+'.msgpack'),SOURCE_PLAN)
            actual = Prior(est).apply(weights,data,1,key)
            ref = est.apply(weights,empty,1,key)
            np.testing.assert_allclose(actual,ref,atol=1e-6)
            np.testing.assert_array_equal(actual[mask],v[mask])
            changed = Prior(est).apply(weights,(-past,valid,-v,mask),1,key)
            np.testing.assert_allclose(actual[~mask],changed[~mask],atol=1e-6)


if __name__ == '__main__':
    test_thresholds()
    test_empty_prefix()
    print('P0 CPU checks passed')
