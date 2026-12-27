"""Verify the continuous mission wrapper's privacy, boundaries and no-reset behavior."""
import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.env import JaxRaceEnv
from icrl_bench.envs.f1tenth.continuous_icrl import ContinuousLapICRL


def make_task(batch=4, steps=64, **kw):
    return ContinuousLapICRL(JaxRaceEnv.from_track_name(
        "CircleDrift",batch_size=batch,timestep=.01,max_episode_steps=steps,
        steering_delay_steps=0,termination_boundary_margin_ratio=1.0),**kw)


def test_privacy_and_continuity():
    task=make_task()
    rng=jax.random.PRNGKey(3)
    s,o=task.reset(rng)
    assert o.shape[0]==4 and task.teacher_context(s).shape==(4,14)
    assert np.all(np.asarray((s.grip_atlas<1).sum(1))==1)
    other=s._replace(grip_atlas=jnp.roll(s.grip_atlas,1,axis=1))
    base,_=task.env.observe(s.vehicle.x)
    np.testing.assert_array_equal(o,task._observation(other,base))
    assert not np.array_equal(task.teacher_context(s),task.teacher_context(other))
    # Normalization cannot change when defining a different OOD distribution.
    ood=make_task(low_sectors=2,low_grip=(.60,.70))
    np.testing.assert_array_equal(task.teacher_context(s),ood.teacher_context(s))
    a=jnp.broadcast_to(jnp.array([.12,-.52],jnp.float32),(4,2))
    step=jax.jit(task.step)
    actual=step(s,a,rng)
    expected=task.env.step(s.vehicle,a,key=rng,auto_reset=False,params=task.parameters(s))
    np.testing.assert_allclose(actual.state.vehicle.x,expected.state.x,rtol=1e-5,atol=1e-6)
    np.testing.assert_array_equal(actual.state.global_params,s.global_params)
    np.testing.assert_array_equal(actual.state.grip_atlas,s.grip_atlas)
    # Exercise the logical lap event by placing cumulative distance just
    # below the first lap (physical state and hidden task remain identical).
    moved=s._replace(distance=jnp.full((4,),task.env.track.length-.000001),
                     risk=jnp.full((4,),.25),
                     vehicle=s.vehicle._replace(x=s.vehicle.x.at[:,3].set(.8)))
    out=step(moved,a,rng)
    assert np.asarray(out.metrics["lap_event"]).all()
    assert np.asarray(out.state.vehicle.step_count==1).all()
    assert np.asarray(out.state.risk>=.25).all()
    np.testing.assert_array_equal(out.state.grip_atlas,moved.grip_atlas)
    base2=task.env.step(moved.vehicle,a,key=rng,auto_reset=False,params=task.parameters(moved))
    np.testing.assert_allclose(out.state.vehicle.x,base2.state.x,rtol=1e-5,atol=1e-6)


def test_terminal_absorbing():
    task=make_task(2,steps=2)
    rng=jax.random.PRNGKey(5)
    s,_=task.reset(rng)
    # Force one pre-step simulated pose outside the track; the other lane
    # stays at rest. This tests terminal semantics, not an actual driving policy.
    yaw=s.vehicle.x[0,4]
    x=s.vehicle.x.at[0,:2].add(jnp.array([-jnp.sin(yaw),jnp.cos(yaw)])*2)
    s=s._replace(vehicle=s.vehicle._replace(x=x))
    a=jnp.broadcast_to(jnp.array([0.,-.6],jnp.float32),(2,2))  # zero desired speed
    step=jax.jit(task.step)
    one=step(s,a,rng)
    assert bool(one.done[0]) and bool(one.state.collision[0])
    two=step(one.state,a,rng)
    three=step(two.state,a,rng)
    assert np.asarray(two.done).all()
    np.testing.assert_array_equal(two.state.reason,jnp.array([1,2]))
    np.testing.assert_array_equal(one.state.vehicle.x[0],two.state.vehicle.x[0])
    np.testing.assert_array_equal(two.state.vehicle.x,three.state.vehicle.x)
    np.testing.assert_array_equal(three.reward,jnp.zeros(2))
    np.testing.assert_array_equal(three.cost,jnp.zeros(2))
    np.testing.assert_array_equal(two.state.risk,three.state.risk)


if __name__=="__main__":
    test_privacy_and_continuity()
    test_terminal_absorbing()
    print("Continuous ICRL public input, shared normalization, physical continuity, persistent budget, absorbing terminal: PASS")
