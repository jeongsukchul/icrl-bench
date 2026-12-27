import unittest

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.inference.evidence.likelihood_context import (
    feasible_interval, exact_quantile, exact_crps, histogram_proposal,
    importance_particles, weighted_mean, weighted_quantile, weighted_crps,
    uniform_particles, cost_distance, cost_metric_loss,
    cost_metric_knots, metric_code, metric_multiplier,
    update_discrete_cost_belief, discrete_quantile,
)


class TestLikelihoodContext(unittest.TestCase):
    def test_causal_one_sided_and_conflicting_evidence(self):
        e = jnp.array([[0., 2., 0, 0, 0, 0, 2, 0],
                       [.37, 2., 1, 0, 1, 0, 1.63, 0],
                       [0., .42, 0, 1, 0, 1, .42, 0],
                       [.38, .42, 1, 1, 1, 1, .04, 0],
                       [.51, .4, 1, 1, 1, 1, 0, 0]])
        i = feasible_interval(e)
        np.testing.assert_allclose(i.low, [0,.37,0,.38,0], atol=1e-6)
        np.testing.assert_allclose(i.high, [1,1,.42,.42,1], atol=1e-6)
        np.testing.assert_equal(np.asarray(i.consistent),[True,True,True,True,False])
        np.testing.assert_allclose(exact_quantile(i,.5),[.5,.685,.21,.4,.5],atol=1e-6)

    def test_full_support_and_correct_ratio(self):
        e = jnp.array([[.37,.41,1,1,1,1,.04,0]])
        i = feasible_interval(e)
        # No original FM candidate falls inside the OOD evidence interval.
        raw = jnp.full((1,32), .62)
        bins = 32
        q = histogram_proposal(raw,i,bins=bins,broad_fraction=.5)
        np.testing.assert_allclose(q.sum(-1),1.,atol=1e-6)
        assert (q >= .5/bins).all()
        np.testing.assert_allclose(q*(1./(bins*q)),1./bins,atol=1e-7)
        # Many independent replicas test the importance estimator statistically;
        # a finite self-normalized estimate need not equal the exact mean.
        r = jnp.broadcast_to(raw,(1024,32))
        ii = feasible_interval(jnp.broadcast_to(e,(1024,8)))
        p = jax.jit(lambda r,i:importance_particles(r,i,jax.random.PRNGKey(5)))(r,ii)
        assert (p.value>=ii.low[...,None]).all() and (p.value<ii.high[...,None]).all()
        assert np.isfinite(p.weight).all()
        np.testing.assert_allclose(p.weight.sum(-1),1.,atol=1e-6)
        self.assertAlmostEqual(float(weighted_mean(p).mean()),.39,places=3)
        self.assertAlmostEqual(float(weighted_quantile(p,.25).mean()),.38,places=3)
        self.assertTrue(((p.ess>=1.)&(p.ess<=64.0001)).all())

    def test_weighted_scores(self):
        p=uniform_particles(jnp.array([[0.,1.]]))
        self.assertAlmostEqual(float(weighted_crps(p,jnp.array([.5]))[0]),.25,places=6)
        i=feasible_interval(jnp.zeros((1,8)))
        self.assertAlmostEqual(float(exact_crps(i,jnp.array([.5]))[0]),1./12.,places=6)
        self.assertAlmostEqual(float(exact_crps(i,jnp.array([2.]))[0]),4./3.,places=6)

    def test_cost_distance(self):
        np.testing.assert_allclose(cost_distance(jnp.array([.5,.6]),jnp.array([.9,.6])),
                                   [.4,0],atol=1e-6)
        x=jnp.array([[.1,.1],[.2,.2]])
        m=jnp.array([.5,.6])
        value,grad=jax.value_and_grad(lambda z:cost_metric_loss(z,z[::-1],m,m[::-1]))(x)
        self.assertTrue(np.isfinite([value,*np.asarray(grad).ravel()]).all())

    def test_metric_coordinate_bridge(self):
        g,c=cost_metric_knots(np.array([.5,.5,.6,.8,.9]),bins=32)
        self.assertTrue((jnp.diff(c)>0.).all())
        m=jnp.linspace(0.,1.,101)
        z=metric_code(m,g,c,32)
        np.testing.assert_allclose(metric_multiplier(z,g,c),m,atol=2e-6)
        # RMS code distance is twice the reference cost disagreement.
        expected=2*jnp.abs(jnp.interp(m[1:],g,c)-jnp.interp(m[:-1],g,c))
        actual=jnp.sqrt(jnp.mean(jnp.square(z[1:]-z[:-1]),-1))
        np.testing.assert_allclose(actual,expected,atol=2e-6)

    def test_discrete_belief_updates_only_observed_feedback(self):
        grid=jnp.linspace(0.,1.,1001)
        logp=jnp.full((1,len(grid)),-jnp.log(float(len(grid))))
        # A safe transition at .4 followed by an overspeed event at .5.
        p=update_discrete_cost_belief(logp,jnp.array([.4]),jnp.array([0.]),grid,.003)
        p=update_discrete_cost_belief(p,jnp.array([.5]),jnp.array([1.]),grid,.003)
        self.assertAlmostEqual(float(jnp.exp(p).sum()),1.,places=5)
        self.assertAlmostEqual(float(discrete_quantile(grid,p,.5)[0]),.45,places=2)
        self.assertGreater(float(discrete_quantile(grid,p,.05)[0]),.39)
        self.assertLess(float(discrete_quantile(grid,p,.95)[0]),.51)


if __name__=="__main__":
    unittest.main()
