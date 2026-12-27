"""Common causal history estimators and ASTEROID-style trial rollouts."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn

from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.context.estimators.native_direct_z import PointHead, GaussianHead, Velocity, samples, decode, gaussian_nll
from icrl_bench.rl.networks import GaussianPolicy, normal_tanh_log_prob


METHODS=("nominal","gaussian","fm")


class HistoryRollout(NamedTuple):
    frames: jax.Array
    events: object
    expert_raw: jax.Array
    expert_valid: jax.Array


def initialize(protocol,settings,key,method):
    k,h=jax.random.split(key)
    encoder,spectral=net.initial_weights(k,protocol.frame_size,settings.action_size)
    encoder={n:v for n,v in encoder.items() if n.startswith(("tstep_encoder.","traj_encoder."))}
    hidden=jnp.zeros(net.WIDTH,jnp.float32)
    if method=="nominal":
        head=PointHead(settings.code_size).init(h,hidden)
    elif method=="gaussian":
        head=GaussianHead(settings.code_size).init(h,hidden)
    elif method=="fm":
        head=Velocity(settings.code_size).init(h,jnp.zeros(settings.code_size),jnp.zeros(1),hidden)
    elif method=="asteroid":
        head=GaussianPolicy(settings.action_size,(128,128),init_log_std=-.5).init(h,hidden)
    else:
        raise ValueError(method)
    stats=dict(norm=dict(mu=jnp.zeros(protocol.frame_size),nu=jnp.ones(protocol.frame_size)),
               z_mean=jnp.zeros(settings.code_size),z_std=jnp.ones(settings.code_size))
    return dict(params=dict(encoder=encoder,head=head),spectral=spectral,stats=stats)


def fit_statistics(frames,valid,z):
    import numpy as np
    x=frames[valid].astype(np.float64)
    mean=x.mean(0)
    return dict(norm=dict(mu=jnp.asarray(mean,jnp.float32),nu=jnp.asarray(x.var(0)+mean**2,jnp.float32)),
                z_mean=jnp.asarray(z.mean(0),jnp.float32),
                z_std=jnp.asarray(np.maximum(z.std(0),.05),jnp.float32))


def make_update(method,settings,opt,attention):
    @jax.jit
    def update(model,opt_state,frames,valid,target,key):
        norm=model["stats"]["norm"]
        spectral=model["spectral"]
        def loss(params):
            h=net.sequence(params["encoder"],spectral,norm,frames,attention=attention)
            if method=="asteroid":
                mean,logstd=GaussianPolicy(settings.action_size,(128,128),init_log_std=-.5).apply(params["head"],h)
                error=-normal_tanh_log_prob(mean,logstd,target)
            else:
                true=jnp.broadcast_to(target[:,None,:],(*frames.shape[:2],settings.code_size))
                if method=="nominal":
                    error=jnp.square(PointHead(settings.code_size).apply(params["head"],h)-true).mean(-1)
                elif method=="gaussian":
                    m,s=GaussianHead(settings.code_size).apply(params["head"],h)
                    error=gaussian_nll(true,m,s)
                else:
                    a,b=jax.random.split(key)
                    noise=jax.random.normal(a,true.shape)
                    time=jax.random.uniform(b,(*true.shape[:-1],1))
                    prediction=Velocity(settings.code_size).apply(params["head"],(1-time)*noise+time*true,time,h)
                    error=jnp.square(prediction-(true-noise)).mean(-1)
            return (jnp.where(valid,error,0.).sum(1)/jnp.maximum(valid.sum(1),1)).sum()/jnp.maximum(valid.any(1).sum(),1)
        value,grad=jax.value_and_grad(loss)(model["params"])
        changes,opt_state=opt.update(grad,opt_state,model["params"])
        params=optax.apply_updates(model["params"],changes)
        spectral=net.advance_spectral(params["encoder"],spectral)
        return dict(model,params=params,spectral=spectral),opt_state,value
    return update


def make_diagnostic(method,settings,nfe,attention):
    @jax.jit
    def measure(model,frames,valid,z,indices,noise):
        h=net.sequence(model["params"]["encoder"],model["spectral"],model["stats"]["norm"],frames,attention=attention)
        h=h[jnp.arange(len(frames))[:,None],indices]
        standard=samples(model["params"],method,h,noise,nfe)
        zhat,clipped=decode(standard,model["stats"])
        scale=model["stats"]["z_std"]
        difference=(zhat-z[:,None,None,:])/scale
        n=zhat.shape[-2]
        pair=jnp.linalg.norm((zhat[..., :,None,:]-zhat[...,None,:,:])/scale,axis=-1)
        energy=jnp.linalg.norm(difference,axis=-1).mean(-1)-.5*pair.sum((-1,-2))/max(n*(n-1),1)
        return dict(energy=energy.mean(),mean_mse=jnp.square(difference.mean(-2)).mean(),
                    sample_mse=jnp.square(difference).mean(),clip=clipped.mean(),
                    particle_std=jnp.std(zhat,-2).mean())
    return measure


def make_collector(protocol,settings,method,hold_steps,nfe):
    learned=method in (*METHODS,"asteroid","asteroid_train")
    asteroid=method in ("asteroid","asteroid_train")
    takeover=method=="asteroid_train"
    oracle=method=="oracle"
    action_dim=settings.action_size
    episodes=protocol.task.episodes
    decisions=protocol.decisions

    @jax.jit
    def collect(model,teacher_params,layouts,budgets,seeds,rng,prior_z):
        home,state=protocol.start(layouts,budgets,seeds)
        worlds=len(budgets)
        if method=="prior" and prior_z.shape!=(worlds,(decisions+hold_steps-1)//hold_steps,settings.code_size):
            raise ValueError("Prior hypothesis array must cover every refresh interval")
        previous=jnp.zeros((worlds,action_dim+3),jnp.float32)
        chosen=jnp.zeros((worlds,settings.code_size),jnp.float32)
        cache=net.init_cache(worlds,decisions) if learned else None
        true_z=None
        if takeover or oracle:
            true_z=teacher.encode_context(teacher_params,jax.vmap(protocol.context)(layouts),settings)
        if oracle:
            chosen=true_z
        if takeover:
            takeover_key,rng=jax.random.split(rng)
            switch=jax.random.randint(takeover_key,(worlds,),0,decisions)
        else:
            switch=jnp.full((worlds,),decisions,jnp.int32)

        def advance(carry,t):
            state,previous,chosen,cache=carry
            public=protocol.public(state,budgets)
            frame=jnp.concatenate((public,previous),-1)
            active=state.episode<episodes
            update_key=jax.random.fold_in(rng,t)
            sampler_key,actor_key=jax.random.split(update_key)
            if learned:
                hidden,cache=net.cached_sequence(model["params"]["encoder"],model["spectral"],
                         model["stats"]["norm"],frame,cache,t)
            if asteroid:
                mean,logstd=GaussianPolicy(action_dim,(128,128),init_log_std=-.5).apply(model["params"]["head"],hidden)
                if takeover:
                    oracle_mean,oracle_logstd=teacher.action_from_code(teacher_params,public,true_z,settings)
                    use_teacher=active & (t>=switch)
                    mean=jnp.where(use_teacher[:,None],oracle_mean,mean)
                    logstd=jnp.where(use_teacher[:,None],oracle_logstd,logstd)
                else:
                    use_teacher=jnp.zeros(worlds,bool)
            else:
                def resample():
                    if method=="prior":
                        return prior_z[:,t//hold_steps,:]
                    noise=jax.random.normal(sampler_key,(worlds,1,settings.code_size))
                    proposal=samples(model["params"],method,hidden,noise,nfe)[:,0]
                    return decode(proposal,model["stats"])[0]
                if not oracle:
                    chosen=jax.lax.cond(t%hold_steps==0,resample,lambda:chosen)
                mean,logstd=teacher.action_from_code(teacher_params,public,chosen,settings)
                use_teacher=jnp.zeros(worlds,bool)
            raw=mean+jnp.exp(logstd)*jax.random.normal(actor_key,mean.shape)
            action=jnp.tanh(raw)
            following,event=protocol.step(state,home,layouts,budgets,action)
            feedback=protocol.completed_feedback(event)
            previous=jnp.where(active[:,None],feedback,previous)
            row=HistoryRollout(frame,event,raw,use_teacher&event.valid)
            return (following,previous,chosen,cache),row

        (final,_,_,_),data=jax.lax.scan(advance,(state,previous,chosen,cache),jnp.arange(decisions))
        return data,final
    return collect
