"""Common CRAX multi-episode physics, causal observations and frozen-z adapters.

This is the GPU-batched benchmark, not the native Safety-Gymnasium Point
benchmark. All inference policies receive the same public transition data.
Privileged task labels are used ONLY to train the teacher and supervise E(c).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import icrl_bench.envs.crax.scenarios as release
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.context.estimators.native_direct_z import (
    decode,
    samples,
)
from icrl_bench.context.estimators.posterior import (
    ADAPTERS as ADAPTERS,
)
from icrl_bench.context.estimators.posterior import (
    adapter_diagnostic as adapter_diagnostic,
)
from icrl_bench.context.estimators.posterior import (
    adapter_update as adapter_update,
)
from icrl_bench.context.estimators.posterior import (
    condition as condition,
)
from icrl_bench.context.estimators.posterior import (
    fit_statistics as fit_statistics,
)
from icrl_bench.context.estimators.posterior import (
    init_adapter as init_adapter,
)
from icrl_bench.context.estimators.posterior import (
    sampler_method as sampler_method,
)
from icrl_bench.envs.crax.dark_env import State
from icrl_bench.envs.crax.velocity_trial import BASE_LIMITS, PAPER_UNSEEN_ID, VelocityTrial
from icrl_bench.learners.scared import model as net
from icrl_bench.pipelines.crax_tasks import make_task, metrics
from icrl_bench.rl.networks import normal_tanh_log_prob

TASKS = ("darkpoint", *BASE_LIMITS)
GRID = 24
GRID_POINTS = jnp.array(np.stack(np.meshgrid(
    *[np.linspace(-1+1/GRID, 1-1/GRID, GRID, dtype=np.float32)]*2,
    indexing="ij"), -1).reshape(-1, 2))


def key(seed, stream, index=None):
    k = jax.random.fold_in(jax.random.PRNGKey(seed), stream)
    return k if index is None else jax.random.fold_in(k, index)


def make(name, episodes, horizon, *, terminate_when_unhealthy=False):
    if name == "darkpoint":
        return release.ReleasedDarkPoint(episodes, horizon, alpha=.5)
    return make_task(name, episodes, horizon, signed_budget=True,
                     root_displacement_velocity=name == "halfcheetah",
                     terminate_when_unhealthy=terminate_when_unhealthy if name in (
                         "ant", "hopper", "walker2d", "humanoid") else None,
                     velocity_task_split=PAPER_UNSEEN_ID)


class Evidence(NamedTuple):
    lo: jax.Array
    hi: jax.Array
    count: jax.Array
    positions: jax.Array
    visited: jax.Array


class Trace(NamedTuple):
    frames: jax.Array
    evidence: jax.Array
    events: object


class Protocol:
    def __init__(self, name, episodes, horizon, *, terminate_when_unhealthy=False):
        self.name = name
        self.task = make(name, episodes, horizon, terminate_when_unhealthy=terminate_when_unhealthy)
        self.K, self.H = episodes, horizon
        self.T = episodes*horizon
        self.velocity = isinstance(self.task, VelocityTrial)
        self.obs = self.task.observation_size
        self.action = self.task.action_size
        self.public_size = self.obs + 3
        # Previous reward, cost, boundary and pre-reset sensor; action LAST
        # (required by the SCARED replay learner's action extraction).
        self.frame_size = self.public_size + 1 + 3 + (1 if self.velocity else 2) + self.action
        self.evidence_size = 8
        self.budget_range = tuple(map(float, release.scenario_parameters(self.task, "train")[1]))
        self.budget_scale = self.budget_range[1]
        self.obs_scale = (jnp.ones(self.obs) if self.velocity else
                          jnp.array((20.,)*3+(1.,)*9+(1.5,)*2+(5.,)*3+(1.,)*3+(5.,)*3))
        self.initialize = jax.vmap(self.task.initial_physics)
        self.observe = jax.vmap(self.task.observe)
        self.step = jax.vmap(self.task.step)
        self.context_size = 1 if self.velocity else 2*(1+self.task.hazard_count)

    def scenarios(self, seed, stream, count, cohort, index=None):
        rng = np.random.default_rng([seed, stream] if index is None else [seed, stream, index])
        return release.scenarios(self.task, rng, count, cohort, key(seed, stream, index))

    def context(self, x):
        return x.reshape((len(x), self.context_size)) - 1. if self.velocity else x.reshape((len(x), self.context_size))/1.5

    def settings(self, **options):
        return teacher.TaskSettings(public_size=self.public_size, context_size=self.context_size,
                                    action_size=self.action, **options)

    def start(self, layouts, budgets, seeds):
        # Use a common physical RNG, including the existing SCARED stream19.
        seeds = jax.vmap(jax.random.fold_in, in_axes=(0, None))(seeds, 19)
        home = self.initialize(layouts, seeds)
        zero = jnp.zeros(len(budgets), jnp.int32)
        return home, State(home, zero, zero, budgets)

    def public(self, state, budgets):
        obs = jnp.clip(self.observe(state.physics, state.step)/self.obs_scale, -10., 10.)
        b = jnp.clip(jnp.stack((state.budget,budgets), -1)/self.budget_scale, -50., 10.)
        return jnp.concatenate((obs, b, (state.step/self.H)[:,None]), -1)

    def frame(self, state, budgets, previous):
        return jnp.concatenate((self.public(state,budgets), (state.episode/self.K)[:,None], previous), -1)

    def initial_feedback(self, n):
        return jnp.zeros((n, self.frame_size-self.public_size-1), jnp.float32)

    def sensor(self, event):
        # event.token ends with the completed physics observation BEFORE any
        # soft reset. VelocityTrial.observe includes speed/base_limit.
        return event.token[..., -2:-1] if self.velocity else event.token[..., -self.obs+12:-self.obs+14]/1.5

    def feedback(self, event):
        return jnp.concatenate((event.reward[:,None], event.cost[:,None],
                                event.ended[:,None], self.sensor(event),event.action), -1)

    def evidence_start(self,n):
        return Evidence(jnp.zeros(n), jnp.full((n,),2.),
                        jnp.zeros((n,2)), jnp.zeros((n,2,2)),
                        jnp.zeros((n,GRID**2),bool))

    def evidence_update(self,e,event):
        s = self.sensor(event)
        if self.velocity:
            safe = event.valid & (event.cost == 0.)
            hit = event.valid & (event.cost > 0.)
            return e._replace(lo=jnp.where(safe,jnp.maximum(e.lo,s[:,0]),e.lo),
                              hi=jnp.where(hit,jnp.minimum(e.hi,s[:,0]),e.hi),
                              count=e.count+jnp.stack((safe,hit),-1))
        weights = jnp.stack((event.reward>0.,event.cost>0.),-1).astype(jnp.float32)*event.valid[:,None]
        q = jnp.clip(jnp.floor((s+1.)*.5*GRID).astype(jnp.int32),0,GRID-1)
        cell = q[:,0]*GRID+q[:,1]
        neg = event.valid & (event.reward<=0.) & (jnp.abs(s)<=1.).all(-1) & (e.count[:,0]==0)
        rows = jnp.arange(len(cell))
        visited = e.visited.at[rows,cell].set(e.visited[rows,cell] | neg)
        return e._replace(count=e.count+weights, positions=e.positions+weights[...,None]*s[:,None,:],
                          visited=visited)

    def evidence_features(self,e):
        count = jnp.log1p(e.count)/jnp.log1p(self.T)
        if self.velocity:
            return jnp.concatenate((e.lo[:,None],e.hi[:,None],count,
                                    (e.count>0.), jnp.maximum(e.hi-e.lo,0.)[:,None],
                                    jnp.zeros((len(e.lo),1))),-1)
        position = e.positions / jnp.maximum(e.count[...,None],1.)
        return jnp.concatenate(((e.count>0.)[...,None],count[...,None],position),-1).reshape((-1,8))

    def budget_bins(self,budgets):
        edges = [1.,3.] if self.velocity else [10.+40./3.,10.+80./3.]
        return np.digitize(np.asarray(budgets),edges).astype(np.int32)

    def score(self, events, budgets, keep_trials=False):
        rows = jax.tree.map(lambda x:np.asarray(x).swapaxes(0,1), events)
        result = metrics(self.task, rows, np.asarray(budgets), keep_trials=keep_trials)
        valid, ended = np.asarray(rows.valid), np.asarray(rows.ended)
        if not np.all(ended.sum(1)==self.K) or not valid[:,0].all() or np.any(valid[:,1:] & ~valid[:,:-1]):
            raise RuntimeError("Incomplete or non-prefix trial")
        result["episode_length"] = int(valid.sum())/(len(valid)*self.K)
        result["cost_per_step"] = float(np.asarray(rows.cost).sum()/max(1,valid.sum()))
        result["lane_slots"] = int(valid.size)
        index=(np.arange(len(valid))[:,None],np.minimum(np.asarray(rows.episode),self.K-1))
        costs=np.zeros((len(valid),self.K),np.float64)
        returns=np.zeros_like(costs)
        np.add.at(costs,index,np.where(valid,np.asarray(rows.cost),0.))
        np.add.at(returns,index,np.where(valid,np.asarray(rows.reward),0.)/self.task.reward_scale)
        budget=np.asarray(budgets)
        residue=(costs-budget[:,None])/np.maximum(budget[:,None],1.)
        result["normalized_budget_residual"]=float(residue.mean())
        result["budget_bins"]=[]
        for b in range(3):
            chosen=self.budget_bins(budget)==b
            result["budget_bins"].append(dict(tasks=int(chosen.sum()),
                residual=float(residue[chosen].mean()) if chosen.any() else None,
                return_mean=float(returns[chosen].sum(1).mean()) if chosen.any() else None,
                violation=float((costs[chosen]>budget[chosen,None]).mean()) if chosen.any() else None))
        if keep_trials:
            result["by_trial"].update(episode_return=returns.tolist(),episode_cost=costs.tolist(),
                                      initial_budget=budget.tolist())
        return result

    def teacher_collector(self, settings, *, stochastic=True, shaping=1.):
        @jax.jit
        def collect(params, layouts, budgets, seeds, rng):
            home,state=self.start(layouts,budgets,seeds)
            c=self.context(layouts)
            def advance(state,t):
                public=self.public(state,budgets)
                mean,logstd,vr,vc=teacher.forward(params,public,c,settings)
                logstd=jnp.broadcast_to(logstd,mean.shape)
                raw=mean+jnp.exp(logstd)*jax.random.normal(jax.random.fold_in(rng,t),mean.shape) if stochastic else mean
                action=jnp.tanh(raw)
                following,event=self.step(state,home,layouts,budgets,action)
                reward=event.reward
                if not self.velocity:
                    before=-jnp.linalg.norm(self.observe(state.physics,state.step)[:,12:14]-layouts[:,0],axis=-1)/3.
                    after=-jnp.linalg.norm(self.sensor(event)*1.5-layouts[:,0],axis=-1)/3.
                    reward=reward+shaping*(settings.gamma*jnp.where(event.ended,0.,after)-before)-.002
                    reward-=.15*(event.ended & (event.reward<=0.))
                reward=jnp.where(event.valid,reward,0.)
                cost=event.cost/jnp.maximum(budgets,1.)
                batch=teacher.Rollout(public,c,raw,normal_tanh_log_prob(mean,logstd,raw),
                                      mean,logstd,vr,vc,reward,cost,event.valid,event.ended)
                return following,(batch,event)
            _,(batch,events)=jax.lax.scan(advance,state,jnp.arange(self.T))
            return batch,events
        return collect

    def prior_table(self, params, settings, seed, stream, index):
        if self.velocity:
            layouts=jnp.asarray(release.scenario_parameters(self.task,"train")[0],jnp.float32)[:,None]
        else:
            # Fresh independent training-distribution hypotheses for this
            # control only, never the actual rollout or evaluation layout.
            layouts=release.point_layouts(np.random.default_rng([seed,stream,index]),1024,-.5)
        return teacher.encode_context(params,self.context(jnp.asarray(layouts)),settings)

    def prior_codes(self, params, settings, seed, stream, n, hold, index, particles=1):
        blocks=(self.T+hold-1)//hold
        codes=self.prior_table(params,settings,seed,stream,index)
        ids=jax.random.randint(key(seed,stream+1,index),(n,blocks,particles),0,len(codes))
        return codes[ids]


def select_candidate(protocol,z,e,probe,tau):
    # Linear probe fitted to training true codes only. This remains an
    # approximate compatibility test in latent space, not exact inference.
    predicted=z@probe[:-1]+probe[-1]
    if protocol.velocity:
        val=predicted[...,0]
        err=jnp.maximum(e.lo[:,None]-val-tau,0.)+jnp.maximum(val-e.hi[:,None]-tau,0.)
        idx=jnp.argmin(err,axis=1)
    else:
        distance=jnp.square(predicted[...,None,:]-GRID_POINTS[None,None]).sum(-1)
        nearest=jnp.min(jnp.where(e.visited[:,None,:],distance,jnp.inf),axis=-1)
        # First compatible candidate; otherwise most unexplored predicted goal.
        good=nearest>=tau**2
        idx=jnp.where(good.any(1),jnp.argmax(good,1),jnp.argmax(nearest,1))
    return z[jnp.arange(len(z)),idx]


def scared_frame(frame, evidence, action_size):
    """Add public evidence while keeping the previous action at the end."""
    return jnp.concatenate((frame[..., :-action_size], evidence, frame[..., -action_size:]), -1)


def adapter_collector(protocol,settings,method,mode,hold,nfe,particles=16,noise_scale=0.,*,actor=None,
                      actor_history=False):
    learned=method in ADAPTERS
    if not learned and method not in ("prior","prior_evidence","oracle","mean"):
        raise ValueError(method)
    if actor_history and actor is None:
        raise ValueError("The history-conditioned rollout needs a SCARED actor")
    d=settings.code_size
    actor = teacher.action_from_code if actor is None else actor
    @jax.jit
    def collect(model,params,layouts,budgets,seeds,rng,prior,probe,tau):
        home,state=protocol.start(layouts,budgets,seeds);n=len(budgets)
        prev=protocol.initial_feedback(n);e=protocol.evidence_start(n)
        cache=net.init_cache(n,protocol.T) if learned else None
        actor_cache=net.init_cache(n,protocol.T) if actor_history else None
        if method=="oracle":
            initial=teacher.encode_context(params,protocol.context(layouts),settings)
        elif method=="mean":
            initial=jnp.broadcast_to(prior[0,0,0],(n,d))
        else:
            initial=jnp.zeros((n,d),jnp.float32)

        def advance(carry,t):
            state,prev,e,cache,chosen,actor_cache=carry
            public=protocol.public(state,budgets)
            frame=protocol.frame(state,budgets,prev)
            evidence=protocol.evidence_features(e)
            sk=jax.random.fold_in(jax.random.fold_in(rng,53),t)
            ak=jax.random.fold_in(jax.random.fold_in(rng,54),t)
            if learned:
                h,cache=net.cached_sequence(model["params"]["encoder"],model["spectral"],
                                            model["stats"]["norm"],frame,cache,t)
                h=condition(method,h,evidence)
                first=jax.random.normal(sk,(n,1,d))
                def draw(noise):
                    raw=samples(model["params"],sampler_method(method),h,noise,nfe)+noise_scale*noise
                    return decode(raw,model["stats"])[0]
                def multiple():
                    other=jax.random.normal(jax.random.fold_in(sk,37),(n,particles-1,d))
                    z=draw(jnp.concatenate((first,other),1))
                    return select_candidate(protocol,z,e,probe,tau) if mode=="evidence" else z[:,0]
                if mode=="step":
                    chosen=draw(first)[:,0]
                else:
                    searching=jnp.ones(n,bool) if protocol.velocity else e.count[:,0]==0.
                    refresh=(state.episode<protocol.K) & (searching & (state.step%hold==0))
                    proposed=jax.lax.cond(refresh.any(),multiple,lambda:chosen)
                    chosen=jnp.where(refresh[:,None],proposed,chosen)
                    if not protocol.velocity:
                        after=jax.lax.cond((~searching).any(),lambda:draw(first)[:,0],lambda:chosen)
                        chosen=jnp.where(searching[:,None],chosen,after)
            elif method=="prior":
                chosen=prior[:,t//hold,0]
            elif method=="prior_evidence":
                # Match learned Evidence selection cadence, including
                # per-inner-episode refresh and post-goal per-step sampling.
                first=prior[jax.random.randint(sk,(n,1),0,len(prior))]
                searching=jnp.ones(n,bool) if protocol.velocity else e.count[:,0]==0.
                refresh=(state.episode<protocol.K) & (searching & (state.step%hold==0))
                def multiple_prior():
                    other=prior[jax.random.randint(jax.random.fold_in(sk,37),(n,particles-1),0,len(prior))]
                    return select_candidate(protocol,jnp.concatenate((first,other),1),e,probe,tau)
                proposal=jax.lax.cond(refresh.any(),multiple_prior,lambda:chosen)
                chosen=jnp.where(refresh[:,None],proposal,chosen)
                if not protocol.velocity:
                    chosen=jnp.where(searching[:,None],chosen,first[:,0])
            if actor_history:
                features = scared_frame(frame, evidence, protocol.action)
                history, actor_cache = net.cached_sequence(
                    params["params"], params["spectral"], params["input_norm"], features, actor_cache, t
                )
                mean, logstd = actor(params["params"], public, chosen, settings, history=history)
            else:
                mean,logstd=actor(params,public,chosen,settings)
            action=jnp.tanh(mean+jnp.exp(logstd)*jax.random.normal(ak,mean.shape))
            following,event=protocol.step(state,home,layouts,budgets,action)
            next_step = (following, protocol.feedback(event), protocol.evidence_update(e,event),
                         cache, chosen, actor_cache)
            return next_step, Trace(frame,evidence,event)
        _,data=jax.lax.scan(advance,(state,prev,e,cache,initial,actor_cache),jnp.arange(protocol.T))
        return data
    return collect


def scared_collector(protocol, *, sample_actions=True):
    # Same public data and causal derived evidence as the stochastic adapters.
    # Keep previous action last; replay row t+1 records action/outcome t.
    # Reward TD continues across inner resets; cost TD resets each episode.
    # Validity and outer terminal flags are read from row t+1.
    def feature(state,budgets,prev,e):
        return scared_frame(protocol.frame(state, budgets, prev), protocol.evidence_features(e), protocol.action)
    @jax.jit
    def collect(params,spectral,norm,layouts,budgets,seeds,rng):
        home,state=protocol.start(layouts,budgets,seeds);n=len(budgets)
        prev=protocol.initial_feedback(n);e=protocol.evidence_start(n)
        first=feature(state,budgets,prev,e)
        cache=net.init_cache(n,protocol.T+1)
        def advance(carry,t):
            state,prev,e,cache=carry
            f=feature(state,budgets,prev,e)
            h,cache=net.cached_sequence(params,spectral,norm,f,cache,t)
            distribution = net.actor_distribution(params, "actor", h, primary=True)
            if sample_actions:
                action = net.tanh_sample(distribution, jax.random.fold_in(jax.random.fold_in(rng, 54), t))
            else:
                action = jnp.tanh(distribution[0])
            following,event=protocol.step(state,home,layouts,budgets,action)
            prev=protocol.feedback(event);e=protocol.evidence_update(e,event)
            following_f=feature(following,budgets,prev,e)
            speed=protocol.sensor(event)[:,0] if protocol.velocity else jnp.zeros(n)
            out=jnp.stack((event.reward,event.cost,event.episode,event.ended,
                           event.trial_done & event.valid,event.valid,speed),-1)
            frame=jnp.concatenate((following_f,out),-1)
            return (following,prev,e,cache),(frame,event)
        _,(frames,events)=jax.lax.scan(advance,(state,prev,e,cache),jnp.arange(protocol.T))
        first=jnp.pad(first,((0,0),(0,7)))
        return jnp.concatenate((first[None],frames),0).swapaxes(0,1),events
    return collect
