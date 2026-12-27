"""Independent checks for the interval sampler and success-conditioned comparison."""
import jax
import numpy as np
from route_evidence import infer,SEEDS,SPLITS,raw


def test_measure():
    # One invalid padded transition, two crossing costs (one outside any gate),
    # overlapping exclusions plus a negative outside the reward disc's x-range.
    x = np.zeros((8,14),'f')
    x[:,-5:-3] = [[.5,-.6],[.5,.3],[1.,-.4],[1.,-.3],[.9,.3],[.7,0.],[1.,.55],[1.,0.]]
    x[:2,-3]=1
    x[6,-1]=1
    n = 4096
    u = (np.arange(n)+.5)/n
    for count in (6,7):
        g,y,mass,allowed = map(np.asarray,jax.jit(infer)(
            np.repeat(x[None],n,0),np.tile(np.arange(8)<count,(n,1)),np.stack((u,u),1).astype('f')))
        np.testing.assert_array_equal(g,1+(u>.5))
        assert np.all(allowed==[False,True,True])
        a = np.sqrt(.115**2-.1**2)
        gaps = [(-.75,-.515),(-.185,.3-a),(.3+a,.75)] if count==6 else [(.435,.665)]
        total = sum(h-l for l,h in gaps)
        np.testing.assert_allclose(mass,total,atol=1.e-6)
        v = u*total
        expected = 0.
        for l,h in gaps:
            expected += np.where((v>=0)&(v<h-l),l+v,0.)
            v -= h-l
        np.testing.assert_allclose(y,expected,atol=1.e-6)
    print('Analytic inverse CDF, overlapping intervals, validity, unsafe crossing and positive intersection OK')


def test_matched():
    for sp in SPLITS:
        for s in SEEDS:
            with np.load(raw(144,s,'PosteriorWrite',sp)) as w, np.load(raw(144,s,'PosteriorAll',sp)) as a:
                before = w['reward'].cumsum(1)==w['reward']
                for key in ('xy','reward','length','cost','executed'):
                    np.testing.assert_array_equal(w[key][before],a[key][before])
                assert not w['flags'][...,2][before].any()
                assert not w['flags'][...,4][before].any()
                assert np.array_equal(w['reward'].cumsum(1)>0,a['reward'].cumsum(1)>0)
                after = ~before
                print(sp,s,'after first success',after.sum(),'wins Write/All',
                      w['reward'][after].sum(),a['reward'][after].sum())
    print('Matching verified through first success for all worlds')


if __name__=='__main__':
    test_measure()
    test_matched()
