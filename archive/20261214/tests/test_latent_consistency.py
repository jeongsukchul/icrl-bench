"""Numerical and masking checks for the new FM/Student objectives."""
import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.imitation.latent_consistency import gaussian_teacher_kl, interval_consistency


def evidence(lo, hi, safe, hit):
    return jnp.asarray([lo, hi, 0., 0., safe, hit, hi-lo, 0.], jnp.float32)


def test_interval_penalizes_every_inconsistent_particle():
    e = evidence(.4, .5, 1, 1)[None]
    valid = jnp.ones(1, bool)
    good = jnp.array([[.44, .46]])
    bad = jnp.array([[.44, .75]])
    x, _ = interval_consistency(good, e, valid)
    y, _ = interval_consistency(bad, e, valid)
    mixture, _ = interval_consistency(bad, e, valid, reduction="mixture")
    assert float(x) < float(y)
    assert float(mixture) < float(y)
    grad = jax.grad(lambda z: interval_consistency(z, e, valid)[0])(bad)
    assert float(grad[0, 1]) > 0.


def test_one_sided_and_unknown_evidence():
    e = jnp.stack([evidence(.4, 2., 1, 0), evidence(0., .5, 0, 1),
                   evidence(0., 2., 0, 0), evidence(.6, .5, 1, 1),
                   evidence(.4, .5, 1, 1)])
    z = jnp.array([[.25], [.75], [.9], [.9], [.9]])
    valid = jnp.array([True, True, True, True, False])
    fun = lambda v: interval_consistency(v, e, valid)[0]
    grad = np.asarray(jax.grad(fun)(z)).reshape(-1)
    assert grad[0] < 0 and grad[1] > 0
    np.testing.assert_allclose(grad[2:], 0.)
    _, metrics = interval_consistency(z, e, valid)
    np.testing.assert_allclose(metrics["consistency_observed_fraction"], .5)


def test_small_and_huge_probability_are_finite():
    e = evidence(.4, .4001, 1, 1)[None]
    z = jnp.array([[1e3, -1e3]])
    f = lambda x: interval_consistency(x, e, jnp.ones(1, bool))[0]
    assert bool(jnp.isfinite(f(z)))
    assert bool(jnp.isfinite(jax.grad(f)(z)).all())


def test_teacher_kl_is_exact_and_global():
    ref = (jnp.zeros((4, 3, 2)), jnp.full((4, 3, 2), -.6))
    student_same = tuple(jnp.broadcast_to(x[..., None, :], (4, 3, 7, 2)) for x in ref)
    valid = jnp.array([[1,1,1], [1,1,0], [1,0,0], [1,1,1]], bool)
    count = valid.sum()
    zero = gaussian_teacher_kl(student_same, ref, valid, count)
    assert float(zero) == 0.
    student = (student_same[0] + .1, student_same[1] + .05)
    full = gaussian_teacher_kl(student, ref, valid, count)
    split = sum(gaussian_teacher_kl(tuple(x[i:i+2] for x in student),
                                  tuple(x[i:i+2] for x in ref), valid[i:i+2], count)
                for i in (0,2))
    expected = .5 * (np.exp(.1) - 1 - .1 + .1**2 * np.exp(1.2))
    np.testing.assert_allclose(full, expected, rtol=1e-5)
    np.testing.assert_allclose(full, split, rtol=1e-6)
    grad = jax.grad(lambda x: gaussian_teacher_kl((x, student[1]), ref, valid, count))(student[0])
    assert np.all(np.asarray(grad)[np.asarray(valid)] > 0)
    assert np.all(np.asarray(grad)[~np.asarray(valid)] == 0)
