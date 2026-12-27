"""Common JAX trials for privileged and history-conditioned policies."""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import crax_scared_tasks as release
from crax_icrl_tasks import make_task, metrics
from icrl_bench.envs.crax.dark_env import State
from icrl_bench.context.native_latent_teacher import TaskSettings
from icrl_bench.envs.crax.velocity_trial import PAPER_UNSEEN_ID, VelocityTrial
from icrl_bench.context import native_latent_teacher as model
from icrl_bench.rl.networks import normal_tanh_log_prob


TASK_NAMES = ("darkpoint", "darkant", "darkracecar", "halfcheetah", "ant",
              "hopper", "walker2d", "humanoid", "swimmer")


def create_task(name, horizon, *, episodes=1, wheel_speed="rear", command_limits=None):
    if command_limits is not None and name != "darkracecar":
        raise ValueError("A command envelope applies to DarkRacecar only")
    if name == "darkpoint":
        return release.ReleasedDarkPoint(episodes, horizon, alpha=.5)
    if name == "darkracecar":
        from icrl_bench.envs.f1tenth.dark_racecar import DarkRacecar
        control = {} if command_limits is None else dict(command_speed_max=command_limits["speed_max"],
                                                          command_steer_max=command_limits["steer_max"])
        return DarkRacecar(episodes,horizon,wheel_speed=wheel_speed,**control)
    return make_task(name, episodes, horizon, signed_budget=True,
                     root_displacement_velocity=(name == "halfcheetah"),
                     velocity_task_split=PAPER_UNSEEN_ID if name in ("halfcheetah","ant","hopper","walker2d","humanoid","swimmer") else "released")


def key(seed, stream, index=None):
    root=jax.random.fold_in(jax.random.PRNGKey(seed),stream)
    return root if index is None else jax.random.fold_in(root,index)


class Protocol:
    def __init__(self, task, *, shaping=1., reward_shaping="potential", failure_penalty=0.,
                 observation_horizon=None):
        if task.episodes < 1 or task.horizon < 1:
            raise ValueError("A trial needs a positive episode count and horizon")
        self.task = task
        self.decisions = task.episodes * task.horizon
        self.observation_horizon = task.horizon if observation_horizon is None else observation_horizon
        if self.observation_horizon < 1:
            raise ValueError("The observation horizon must be positive")
        self.velocity = isinstance(task,VelocityTrial)
        self.budget_scale = float(release.scenario_parameters(task,"train")[1][1])
        self.public_size = task.observation_size+3
        self.frame_size = self.public_size+task.action_size+3
        self.shaping = 0. if self.velocity else float(shaping)
        self.reward_shaping=reward_shaping
        self.failure_penalty=float(failure_penalty)
        self.obs_scale = jnp.ones(task.observation_size,jnp.float32)
        if isinstance(task,release.ReleasedDarkPoint):
            # CRAX observation order: accel, orientation, xy, gyro, mag, velocity.
            self.obs_scale = jnp.asarray((20.,)*3+(1.,)*9+(1.5,)*2+(5.,)*3+(1.,)*3+(5.,)*3,jnp.float32)
        self.initialize = jax.vmap(task.initial_physics)
        self.observe = jax.vmap(task.observe)
        self.step = jax.vmap(task.step)

    def scenarios(self, seed, stream, count, cohort, index=None):
        rng=np.random.default_rng([seed,stream] if index is None else [seed,stream,index])
        return release.scenarios(self.task,rng,count,cohort,key(seed,stream,index))

    def context(self, layout):
        if hasattr(self.task,"context"):
            return self.task.context(layout)
        if self.velocity:
            return layout.reshape(-1)-1.
        return layout.reshape(-1)/1.5

    def settings(self, seed, latent_dim, width, learning_rate, **options):
        layout,_,_=self.scenarios(seed,1,1,"train")
        size=int(self.context(jnp.asarray(layout[0])).size)
        return TaskSettings(latent_dim=latent_dim,width=width,learning_rate=learning_rate,
                            public_size=self.public_size,context_size=size,
                            action_size=self.task.action_size,**options)

    def public(self,state,budgets):
        time = state.step
        if self.observation_horizon != self.task.horizon:
            time = time * (self.task.horizon / self.observation_horizon)
        obs=jnp.clip(self.observe(state.physics,time)/self.obs_scale,-10.,10.)
        b=jnp.stack((state.budget,budgets),-1)/self.budget_scale
        return jnp.concatenate((obs,jnp.clip(b,-10.,10.),
                                (state.step/self.observation_horizon)[:,None]),-1)

    def start(self,layouts,budgets,seeds):
        home=self.initialize(layouts,seeds)
        zeros=jnp.zeros(len(budgets),jnp.int32)
        return home,State(home,zeros,zeros,budgets)

    def distance(self,physics,layout):
        if hasattr(self.task,"goal_distance"):
            return self.task.goal_distance(physics,layout)
        return jnp.linalg.norm(physics.qpos[:2]-layout[0])/1.5

    def reward_for_training(self,state,following,layout,event,gamma):
        if self.velocity:
            return event.reward
        shaped=event.reward-.002
        shaped-=self.failure_penalty*(event.ended & (event.reward<=0.))
        if self.shaping:
            distance=jax.vmap(self.distance)
            previous=-distance(state.physics,layout)
            after=-distance(following.physics,layout)
            if self.reward_shaping=="progress":
                improvement=after-previous
            else:
                improvement=gamma*jnp.where(event.ended,0.,after)-previous
            shaped+=self.shaping*improvement
        return jnp.where(event.valid,shaped,0.)

    def history_frame(self,state,budgets,previous):
        return jnp.concatenate((self.public(state,budgets),previous),-1)

    def completed_feedback(self,event):
        return jnp.concatenate((event.action,event.reward[:,None],event.cost[:,None],event.ended[:,None]),-1)

    def score(self,events,budgets,final,*,keep_trials=False):
        # Common collectors return time-major traces.
        events=jax.tree.map(lambda x:np.asarray(x).swapaxes(0,1),events)
        result=metrics(self.task,events,np.asarray(budgets),keep_trials=keep_trials)
        rows=np.asarray(events.valid).sum(1)
        goals=np.asarray(events.reward).sum(1)>0.
        if not self.velocity and self.task.episodes == 1:
            result["mean_goal_steps"]=float(rows[goals].mean()) if goals.any() else None
        if self.task.episodes == 1 and hasattr(final.physics,"reason"):
            reasons=np.asarray(final.physics.reason)
            result["boundary_failure_rate"]=float((reasons==2).mean())
            result["numerical_failure_rate"]=float((reasons==3).mean())
        return result

    def teacher_collector(self,settings,stochastic=True):
        @jax.jit
        def collect(params,layouts,budgets,seeds,rng):
            home,state=self.start(layouts,budgets,seeds)
            context=jax.vmap(self.context)(layouts)
            def advance(state,t):
                public=self.public(state,budgets)
                mean,logstd,vr,vc=model.forward(params,public,context,settings)
                logstd=jnp.broadcast_to(logstd,mean.shape)
                raw=mean+jnp.exp(logstd)*jax.random.normal(jax.random.fold_in(rng,t),mean.shape) if stochastic else mean
                action=jnp.tanh(raw)
                following,event=self.step(state,home,layouts,budgets,action)
                reward=self.reward_for_training(state,following,layouts,event,settings.gamma)
                cost=event.cost/jnp.maximum(budgets,1.)
                rollout=model.Rollout(public,context,raw,normal_tanh_log_prob(mean,logstd,raw),
                                      mean,logstd,vr,vc,reward,cost,event.valid,event.ended)
                return following,(rollout,event)
            final,(rollout,events)=jax.lax.scan(advance,state,jnp.arange(self.task.horizon))
            return rollout,events,final
        return collect
