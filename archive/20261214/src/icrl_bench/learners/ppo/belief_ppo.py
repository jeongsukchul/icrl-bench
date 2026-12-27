"""Full-trial asymmetric PPO-Lag for hidden-task adaptation.

A single cost network predicts a vector of remaining cost contributions,
one coordinate per inner episode. The weighted value is the dot product
with the fixed per-episode dual multipliers. This avoids training a stale
scalar target every time the multiplier changes.
"""
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.core import unfreeze

from icrl_bench.context.estimators import belief_flow
from icrl_bench.imitation import explicit_icrl as icrl
from icrl_bench.learners.scared import model as net
from icrl_bench.pipelines.dark_learning import MLP, weighted_mean
from icrl_bench.rl.networks import normal_tanh_log_prob


class Batch(NamedTuple):
    prefix: jax.Array
    observation: jax.Array
    budget: jax.Array
    action: jax.Array
    raw: jax.Array
    old_logprob: jax.Array
    old_mean: jax.Array
    old_logstd: jax.Array
    particles: jax.Array | None
    reward: jax.Array
    cost: jax.Array
    episode: jax.Array
    valid: jax.Array
    outer_done: jax.Array
    privileged: jax.Array
    initial_budget: jax.Array


class Targets(NamedTuple):
    advantage: jax.Array
    reward: jax.Array
    cost: jax.Array


class CriticData(NamedTuple):
    features: jax.Array
    reward_return: jax.Array
    cost_return: jax.Array
    valid: jax.Array
    cost_mask: jax.Array


def prepare(rollout, episodes):
    own=rollout.trial.student
    prefix=jnp.pad(jnp.asarray(rollout.trial.token[:,:-1]),((0,0),(1,0),(0,0)))
    return Batch(prefix,own.observation,own.budget,own.action,rollout.raw,rollout.old_logprob,rollout.old_mean,rollout.old_logstd,
                 rollout.particles,
                 own.reward,own.cost,own.episode,own.valid,
                 own.ended & (own.episode==episodes-1),rollout.privileged,rollout.initial_budget)


def zero_head(module,key,x):
    p=unfreeze(module.init(key,x))
    layer=p["params"]["Dense_2"]
    layer["kernel"]=jnp.zeros_like(layer["kernel"])
    layer["bias"]=jnp.zeros_like(layer["bias"])
    return p


def add_critics(model,key,episodes,privileged_size=43,*,asymmetric=True):
    size=net.WIDTH+23+2+(privileged_size if asymmetric else 0)
    if "posterior" in model:
        size+=belief_flow.CODE_SIZE
    keys=jax.random.split(key,2)
    params=dict(model["params"])
    params["reward_value"]=zero_head(MLP(1,(128,128)),keys[0],jnp.zeros(size))
    params["cost_value"]=zero_head(MLP(episodes,(128,128)),keys[1],jnp.zeros(size))
    return dict(model,params=params)


def history(model,batch):
    return net.sequence(model["params"]["encoder"],model["spectral"],model["norm"],batch.prefix)


def critic_features(hidden,batch,episodes,asymmetric,belief=None):
    parts=[jax.lax.stop_gradient(hidden),jnp.clip(batch.observation,-10.,10.),
           batch.budget[...,None]/50.,batch.episode[...,None]/max(episodes-1,1)]
    if asymmetric:
        parts.append(batch.privileged)
    if belief is not None:
        parts.append(jax.lax.stop_gradient(belief))
    return jnp.concatenate(parts,axis=-1)


def values(model,hidden,batch,episodes,asymmetric,belief=None):
    x=critic_features(hidden,batch,episodes,asymmetric,belief)
    r=MLP(1,(128,128)).apply(model["params"]["reward_value"],x)[...,0]
    c=MLP(episodes,(128,128)).apply(model["params"]["cost_value"],x)
    c=jnp.where(jnp.arange(episodes)>=batch.episode[...,None],c,0.)
    return r,c


def forward(model,batch,episodes,asymmetric,belief_features=None):
    hidden=history(model,batch)
    z=icrl.project(model["params"],hidden)
    if batch.particles is not None:
        z=belief_flow.pool_features(model,z,batch.particles)
    if belief_features is not None:
        z=belief_features(model,hidden,z)
    mean,logstd=icrl.actor(model["params"],batch.observation,batch.budget,z,2)
    vr,vc=values(model,hidden,batch,episodes,asymmetric,z if batch.particles is not None else None)
    lp=normal_tanh_log_prob(mean,logstd,batch.raw)
    return lp,vr,vc,logstd,z,mean


def exact_gaussian_kl(old_mean,old_logstd,mean,logstd):
    """KL(old || new); tanh is an invertible change of variables."""
    return jnp.maximum(jnp.sum(logstd-old_logstd+
                       .5*(jnp.exp(2*(old_logstd-logstd))+
                           jnp.square((old_mean-mean)*jnp.exp(-logstd))-1.),axis=-1),0.)


def full_trial_gae(reward,value,valid,outer_done,gae_lambda=1.):
    """Batch-major arrays, scalar/vector signal. Undiscounted trial objective.

    Inner reset does not mask reward or cost credit; only trial end or padding.
    """
    trailing=value.ndim-2
    shape=(*valid.shape,*([1]*trailing))
    active=valid.reshape(shape).astype(jnp.float32)
    continues=(valid & ~outer_done).reshape(shape).astype(jnp.float32)
    value=value*active
    next_value=jnp.concatenate((value[:,1:],jnp.zeros_like(value[:,:1])),axis=1)
    delta=(reward+continues*next_value-value)*active
    def scan(carry,pair):
        d,mask=pair
        out=d+gae_lambda*mask*carry
        return out,out
    _,adv=jax.lax.scan(scan,jnp.zeros_like(value[:,0]),(delta.swapaxes(0,1),continues.swapaxes(0,1)),reverse=True)
    adv=adv.swapaxes(0,1)*active
    return adv+value,adv


def target_values(batch,vr,vc,multiplier,episodes,gae_lambda=1.,cost_objective="normalized_cost",cost_gae_lambda=None):
    if cost_objective=="normalized_cost":
        signal=batch.cost/batch.initial_budget[:,None]
    elif cost_objective=="crossing":
        signal=((batch.budget>=0)&(batch.budget-batch.cost<0)).astype(jnp.float32)
    else:
        raise ValueError("Unknown cost objective")
    per_episode=jax.nn.one_hot(batch.episode,episodes)*signal[...,None]*batch.valid[...,None]
    reward_return,reward_advantage=full_trial_gae(batch.reward,vr,batch.valid,batch.outer_done,gae_lambda)
    cost_return,cost_advantage=full_trial_gae(per_episode,vc,batch.valid,batch.outer_done,
                                             gae_lambda if cost_gae_lambda is None else cost_gae_lambda)
    # No separate advantage normalizations: preserve the dual's actual units.
    combined=reward_advantage-jnp.sum(cost_advantage*multiplier,axis=-1)
    mean=weighted_mean(combined,batch.valid)
    std=jnp.sqrt(weighted_mean(jnp.square(combined-mean),batch.valid))
    adv=jnp.where(batch.valid,(combined-mean)/jnp.maximum(std,1e-3),0.)
    return Targets(adv,reward_return,cost_return)


def make_infer(episodes,asymmetric=True,belief_features=None):
    @jax.jit
    def infer(model,batch):
        lp,vr,vc,_,_,_=forward(model,batch,episodes,asymmetric,belief_features)
        return lp,vr,vc
    return infer


def make_critic_data(episodes,asymmetric=True,cost_objective="normalized_cost"):
    @jax.jit
    def prepare_data(model,batch):
        h=history(model,batch)
        belief=None
        if batch.particles is not None:
            belief=belief_flow.pool_features(model,icrl.project(model["params"],h),batch.particles)
        features=critic_features(h,batch,episodes,asymmetric,belief)
        vr=jnp.zeros_like(batch.reward)
        vc=jnp.zeros((*batch.reward.shape,episodes),jnp.float32)
        target=target_values(batch,vr,vc,jnp.zeros(episodes),episodes,1.,cost_objective)
        return CriticData(features,target.reward,target.cost,batch.valid,
                          batch.valid[...,None]&(jnp.arange(episodes)>=batch.episode[...,None]))
    return prepare_data


def critic_prediction(parameters,data,episodes):
    r=MLP(1,(128,128)).apply(parameters["reward_value"],data.features)[...,0]
    c=MLP(episodes,(128,128)).apply(parameters["cost_value"],data.features)
    return r,jnp.where(data.cost_mask,c,0.)


def make_critic_step(optimizer,episodes):
    @jax.jit
    def step(parameters,state,data,reward_scale,cost_scale):
        def loss(params):
            r,c=critic_prediction(params,data,episodes)
            rloss=.5*weighted_mean(jnp.square((r-data.reward_return)/reward_scale),data.valid)
            closs=.5*weighted_mean(jnp.square((c-data.cost_return)/cost_scale),data.cost_mask)
            return rloss+closs,(rloss,closs)
        (value,losses),grad=jax.value_and_grad(loss,has_aux=True)(parameters)
        changes,state=optimizer.update(grad,state,parameters)
        return optax.apply_updates(parameters,changes),state,losses
    return step


def make_kl(belief_features=None):
    @jax.jit
    def measure(model,batch):
        hidden=history(model,batch)
        z=icrl.project(model["params"],hidden)
        if batch.particles is not None:
            z=belief_flow.pool_features(model,z,batch.particles)
        if belief_features is not None:
            z=belief_features(model,hidden,z)
        mean,logstd=icrl.actor(model["params"],batch.observation,batch.budget,z,2)
        kl=exact_gaussian_kl(batch.old_mean,batch.old_logstd,mean,logstd)
        return jnp.where(batch.valid,kl,0.).sum(),batch.valid.sum()
    return measure


def make_update(optimizer,episodes,*,asymmetric=True,ip_weight=.1,entropy=.002,clip=.2,belief_features=None):
    @jax.jit
    def update(model,optstate,batch,targets,reward_scale,cost_scale,reward_mean,reward_std,policy_denominator,policy_step_scale=1.):
        valid=batch.valid
        def objective(params):
            current=dict(model,params=params)
            lp,vr,vc,logstd,z,mean=forward(current,batch,episodes,asymmetric,belief_features)
            diff=jnp.where(valid,lp-batch.old_logprob,0.)
            ratio=jnp.exp(jnp.clip(diff,-20.,20.))
            surrogate=jnp.minimum(ratio*targets.advantage,jnp.clip(ratio,1.-clip,1.+clip)*targets.advantage)
            # Every whole-trial minibatch has the same normalizer, rather
            # than overweighting short trials by dividing by its own length.
            policy=-jnp.where(valid,surrogate,0.).sum()/policy_denominator
            reward_value=.5*weighted_mean(jnp.square((vr-targets.reward)/reward_scale),valid)
            future=jnp.arange(episodes)>=batch.episode[...,None]
            cost_mask=valid[...,None]&future
            cost_value=.5*weighted_mean(jnp.square((vc-targets.cost)/cost_scale),cost_mask)
            ent=weighted_mean(jnp.sum(logstd+.5*math.log(2.*math.pi*math.e),axis=-1),valid)
            # This auxiliary uses observed Student feedback, never hidden task labels.
            prediction=MLP(2).apply(params["predictor"],jnp.concatenate((batch.observation,batch.budget[...,None],
                                                                        batch.action,z[...,:params["latent"]["params"]["bias"].size]),axis=-1))
            ip_reward=weighted_mean(jnp.square(prediction[...,0]-(batch.reward-reward_mean)/reward_std),valid)
            ip_cost=weighted_mean(optax.sigmoid_binary_cross_entropy(prediction[...,1],batch.cost/5.),valid)
            loss=policy+.5*(reward_value+cost_value)-entropy*ent+ip_weight*(ip_reward+ip_cost)
            diagnostics=dict(loss=loss,policy_loss=policy,reward_value_loss=reward_value,cost_value_loss=cost_value,
                             entropy=ent,ip_reward=ip_reward,ip_cost=ip_cost,
                             approx_kl=weighted_mean(jnp.expm1(jnp.clip(diff,-20.,20.))-diff,valid),
                             exact_kl=weighted_mean(exact_gaussian_kl(batch.old_mean,batch.old_logstd,mean,logstd),valid),
                             clip_fraction=weighted_mean(jnp.abs(ratio-1.)>clip,valid),
                             reward_prediction=weighted_mean(vr,valid),
                             cost_prediction=weighted_mean(vc,cost_mask))
            return loss,diagnostics
        (_,metrics),grad=jax.value_and_grad(objective,has_aux=True)(model["params"])
        changes,optstate=optimizer.update(grad,optstate,model["params"])
        changes=dict(changes)
        for name in ("encoder","latent","actor","belief_pool"):
            if name in changes:
                changes[name]=jax.tree.map(lambda x:x*policy_step_scale,changes[name])
        return dict(model,params=optax.apply_updates(model["params"],changes)),optstate,metrics
    return update


def advance_spectral(model):
    return dict(model,spectral=net.advance_spectral(model["params"]["encoder"],model["spectral"]))
