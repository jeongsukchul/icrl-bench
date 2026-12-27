"""Complete native Point trials with a causal public policy and training-only state."""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from crax_native_point import NativeDarkPoint, exchange, new_steps, write_step
from icrl_bench.imitation import explicit_icrl as icrl
from icrl_bench.learners.scared import model as net
from icrl_bench.context.estimators import belief_flow
from icrl_bench.rl.networks import normal_tanh_log_prob

PRIVILEGED_SIZE = 43
TASK_SIZE = 20


class NativeRollout(NamedTuple):
    trial: icrl.Trial
    raw: np.ndarray
    old_logprob: np.ndarray
    old_mean: np.ndarray
    old_logstd: np.ndarray
    particles: np.ndarray | None
    privileged: np.ndarray
    task_context: np.ndarray
    initial_budget: np.ndarray
    counts: dict


class PointBeliefCollector:
    """Preserve the released wrapper's public observation and outer trial semantics."""

    def __init__(self, episodes=20, horizon=75, belief_features=None):
        self.task = NativeDarkPoint(episodes, horizon)
        self.episodes, self.horizon = episodes, horizon
        self.decisions = episodes * horizon
        self.belief_features = belief_features

        @partial(jax.jit, donate_argnums=(4,))
        def act(model, token, obs, budget, cache, position, key):
            if "posterior" in model:
                policy_cache,posterior_cache=cache
            else:
                policy_cache=cache
            hidden, policy_cache = net.cached_sequence(model["params"]["encoder"], model["spectral"], model["norm"],
                                                token, policy_cache, position)
            z = icrl.project(model["params"], hidden)
            particles=None
            if "posterior" in model:
                posterior=model["posterior"]
                conditional,posterior_cache=net.cached_sequence(posterior["encoder"],posterior["spectral"],
                                                                posterior["norm"],token,posterior_cache,position)
                particles=belief_flow.particles(posterior,conditional)
                z=belief_flow.pool_features(model,z,particles)
                cache=(policy_cache,posterior_cache)
            else:
                cache=policy_cache
            if belief_features is not None:
                z = belief_features(model, hidden, z)
            mean, logstd = icrl.actor(model["params"], obs, budget, z, 2)
            raw = mean + jnp.exp(logstd) * jax.random.normal(jax.random.fold_in(key, position), mean.shape, dtype=mean.dtype)
            return jnp.tanh(raw), raw, normal_tanh_log_prob(mean, logstd, raw), mean, logstd, particles, cache

        self.act = act

    def close(self):
        self.task.close()

    def collect(self, model, layouts, budgets, seeds, key, *, contexts=None, teacher=None, privileged=True):
        """One complete public rollout or an ASTEROID prefix plus one expert suffix.

        `teacher` contains settings/weights/guard mode, passed only to the branch
        after the Student prefix. Privileged state is never passed to self.act.
        """
        count = len(budgets)
        contexts = self.episodes if contexts is None else int(contexts)
        environment_episodes = contexts + int(teacher is not None)
        if not 1 <= environment_episodes <= self.episodes:
            raise ValueError("Invalid native trial episode count")
        workers = self.task.pool(count)
        args = [(float(x[0]), self.horizon, environment_episodes, int(s), float(b), teacher is not None)
                for x,b,s in zip(layouts,budgets,seeds,strict=True)]
        initial = exchange(workers, range(count), "reset", args)
        self.task.last_layouts = np.asarray([row[1] for row in initial], np.float64)
        observation = np.asarray([row[0] for row in initial], np.float32)
        remaining = np.asarray(budgets,np.float32).copy()
        if privileged:
            private = exchange(workers,range(count),"belief_state",[None]*count)
            state = np.stack([row[0] for row in private]).astype(np.float32)
            context = np.stack([row[1] for row in private]).astype(np.float32)
        else:
            state=np.zeros((count,PRIVILEGED_SIZE),np.float32)
            context=np.zeros((count,TASK_SIZE),np.float32)
        T = self.decisions
        own = new_steps(count,T,23,2)
        guide = new_steps(count,T,23,2) if teacher is not None else None
        token_size = icrl.token_size(23,2)
        tokens = np.zeros((count,T,token_size),np.float32)
        raw = np.zeros((count,T,2),np.float32)
        logprob = np.zeros((count,T),np.float32)
        old_mean = np.zeros((count,T,2),np.float32)
        old_logstd = np.zeros((count,T,2),np.float32)
        particles=None
        if "posterior" in model:
            particles=np.zeros((count,T,*model["posterior"]["noise"].shape),np.float32)
        true_state = np.zeros((count,T,PRIVILEGED_SIZE),np.float32)
        block = np.broadcast_to(np.arange(T,dtype=np.int32),(count,T)).copy()
        episodes = np.zeros(count,np.int32)
        cache = net.init_cache(count,T)
        if "posterior" in model:
            cache=(cache,net.init_cache(count,T))
        frame = np.zeros((count,token_size),np.float32)
        for t in range(contexts*self.horizon):
            lanes=np.flatnonzero(episodes<contexts)
            if not len(lanes):
                break
            action, unbounded, lp, mean, logstd, sampled, cache=self.act(model,frame,observation,remaining,cache,np.int32(t),key)
            action,unbounded,lp,mean,logstd=map(np.asarray,(action,unbounded,lp,mean,logstd))
            raw[lanes,t]=unbounded[lanes]
            logprob[lanes,t]=lp[lanes]
            old_mean[lanes,t]=mean[lanes]
            old_logstd[lanes,t]=logstd[lanes]
            if particles is not None:
                particles[lanes,t]=np.asarray(sampled)[lanes]
            true_state[lanes,t]=state[lanes]
            if privileged:
                response=exchange(workers,lanes,"belief_step",[action[i].tolist() for i in lanes])
            else:
                response=exchange(workers,lanes,"step",[(action[i].tolist(),False) for i in lanes])
            for i,(result,following_state) in zip(lanes,response,strict=True):
                post,next_budget,reward,cost,ended,outer=result
                write_step(own,i,t,observation[i],remaining[i],action[i],reward,cost,episodes[i],ended)
                tokens[i,t]=np.concatenate((observation[i],[remaining[i]],action[i],[reward,cost],post,[ended]))
                observation[i],remaining[i]=post,next_budget
                if privileged:
                    state[i]=following_state
                episodes[i]+=int(ended)
                if outer!=(episodes[i]==environment_episodes):
                    raise RuntimeError("Native Student outer/inner boundary mismatch")
            frame=tokens[:,t]
        if not np.all(episodes==contexts):
            raise RuntimeError("Incomplete Student history")
        statistics=dict(student_steps=int(own.valid.sum()),teacher_steps=0,teacher_labels=0,teacher_attempts=0,
                        teacher_safe_success=0,teacher_violations=0,guard_forecast_steps=0,guard_interventions=0)
        if teacher is not None:
            waves=exchange(workers,range(count),"learned_teacher_suffix",[teacher]*count)
            statistics["teacher_attempts"]=count
            for i,(wave,interventions,forecast_steps) in enumerate(waves):
                statistics["teacher_steps"]+=len(wave)
                statistics["guard_forecast_steps"]+=forecast_steps
                statistics["guard_interventions"]+=interventions
                cost=sum(result[3] for result,_ in wave)
                success=sum(result[2] for result,_ in wave)>0
                feasible=cost<=float(budgets[i])
                statistics["teacher_violations"]+=int(not feasible)
                if not (success and feasible):
                    continue
                statistics["teacher_safe_success"]+=1
                start=int(own.valid[i].sum())
                end=start+len(wave)
                if end>T or not wave[-1][0][5]:
                    raise RuntimeError("Invalid privileged Teacher suffix")
                for t,(result,action) in enumerate(wave,start):
                    post,next_b,r,c,ended,_=result
                    write_step(guide,i,t,observation[i],remaining[i],action,r,c,contexts,ended)
                    if remaining[i]<0:
                        raise RuntimeError("Unsafe demonstration label")
                    observation[i],remaining[i]=post,next_b
                block[i,start:end]=start
            statistics["teacher_labels"]=int(guide.valid.sum())
            if (guide.valid & own.valid).any():
                raise RuntimeError("Teacher and Student samples overlap")
        return NativeRollout(icrl.Trial(own,guide,tokens,block),raw,logprob,old_mean,old_logstd,particles,true_state,context,np.asarray(budgets,np.float32),statistics)
