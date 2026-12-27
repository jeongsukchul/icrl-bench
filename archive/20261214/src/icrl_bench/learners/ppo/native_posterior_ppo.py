"""Constrained on-policy adaptation of the original frozen-code policy.

Only a copy of Teacher actor and its two existing V networks is trained.
The (Nominal or FM) posterior is frozen. No Q or hidden context is needed.
The same sampled z and causal meta features are stored for PPO likelihoods.
"""
from functools import partial

import jax
import jax.numpy as jnp
import optax

from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.context.estimators import native_direct_z as adapter
from icrl_bench.rl.losses import compute_gae
from icrl_bench.rl.networks import normal_entropy, normal_tanh_log_prob

# Public meta-clock and whether a reward/cost event has been observed. Actual
# remembered goal/cost positions only enter the frozen posterior; the actor
# receives the explicit z, not a direct history embedding or hidden map.
META_SIZE = 3
PUBLIC_SIZE = teacher.PUBLIC_SIZE + META_SIZE


def public(x):
    return jnp.concatenate((x[..., :teacher.PUBLIC_SIZE],
                            x[..., 31:32], x[..., 32:33], x[..., 36:37]), -1)


def initialize_from_teacher(params):
    """Zero-init the additional public features; exact initial actor and V."""
    copied = {k:jax.tree.map(jnp.asarray,params[k])
              for k in ("actor","reward_value","cost_value")}
    for k in copied:
        layer = copied[k]["params"]["Dense_0"]
        w = layer["kernel"]
        layer["kernel"] = jnp.concatenate((w[:teacher.PUBLIC_SIZE],
                                           jnp.zeros((META_SIZE,w.shape[1]),w.dtype),
                                           w[teacher.PUBLIC_SIZE:]),0)
    return copied


def forward(params,p,z,settings):
    mean,ls = teacher.action_from_code(params,p,z,settings)
    r,c = teacher.values_from_code(params,p,z,settings)
    return mean,jnp.broadcast_to(ls,mean.shape),r,c


def make_actor(method,nfe,settings,stochastic=True):
    @partial(jax.jit,donate_argnums=(4,))
    def act(posterior,params,x,z,cache,t,sk,ak,refresh):
        z,clipped,cache = adapter.infer_code(posterior,method,nfe,x,z,cache,t,sk,refresh)
        p = public(x)
        mean,ls,vr,vc = forward(params,p,z,settings)
        raw = mean+jnp.exp(ls)*jax.random.normal(ak,mean.shape) if stochastic else mean
        return jnp.tanh(raw),raw,normal_tanh_log_prob(mean,ls,raw),mean,ls,vr,vc,p,z,clipped,cache
    return act


def make_targets(settings):
    """Outer-task GAE: do not terminate at a soft reset of an inner episode."""
    @jax.jit
    def targets(batch):
        discount = (batch.valid & ~batch.ended).astype(jnp.float32)
        boot = jnp.zeros_like(batch.reward_value[0])
        # An invalid row can supply the bootstrap value of the last valid step.
        # It contributes no residual of its own to the backward GAE scan.
        trunc = ~batch.valid
        rt,ra = compute_gae(batch.reward,batch.reward_value,boot,discount,trunc,
                            gae_lambda=settings.gae_lambda,discounting=1.)
        ct,ca = compute_gae(batch.cost,batch.cost_value,boot,discount,trunc,
                            gae_lambda=settings.cost_gae_lambda,discounting=1.)
        # Common advantage scale preserves lambda's reward/risk units.
        scale = jnp.maximum(teacher.masked_std(ra,batch.valid),.1)
        ra = (ra-teacher.masked_mean(ra,batch.valid))/scale
        ca = (ca-teacher.masked_mean(ca,batch.valid))/scale
        return teacher.Targets(*[jnp.where(batch.valid,x,0.) for x in (rt,ct,ra,ca)])
    return targets


def make_optimizer(params,actor_lr,critic_lr):
    def transform(lr,clip):
        return optax.chain(optax.clip_by_global_norm(clip),optax.adam(lr))
    labels = {k:jax.tree.map(lambda _:"actor" if k=="actor" else "critic",v)
              for k,v in params.items()}
    return optax.multi_transform({"actor":transform(actor_lr,.5),"critic":transform(critic_lr,1.)},labels)


def make_epoch(settings,opt):
    def loss(params,batch,target,mask,multiplier,warm):
        mean,ls,vr,vc = forward(params,batch.public,batch.context,settings)
        lp = normal_tanh_log_prob(mean,ls,batch.raw)
        ratio = jnp.exp(lp-batch.logprob)
        adv = (target.reward_advantage-multiplier*target.cost_advantage)/(1.+multiplier)
        pl = -teacher.masked_mean(jnp.minimum(ratio*adv,jnp.clip(ratio,1.-settings.clip,1.+settings.clip)*adv),mask)
        rv = .5*teacher.masked_mean(jnp.square(target.reward_target-vr),mask)
        cv = .5*teacher.masked_mean(jnp.square(target.cost_target-vc),mask)
        entropy = teacher.masked_mean(normal_entropy(ls),mask)
        total = jnp.where(warm,0.,pl-settings.entropy_cost*entropy)+settings.value_cost*(rv+cv)
        return total,jnp.stack((total,pl,rv,cv,entropy,
                  teacher.masked_mean(batch.logprob-lp,mask),
                  teacher.masked_mean(jnp.abs(ratio-1.)>settings.clip,mask)))

    @jax.jit
    def epoch(p,s,batch,target,indices,masks,multiplier,warm):
        def step(carry,row):
            p,s = carry
            idx,mask = row
            def update(_):
                b,t = jax.tree.map(lambda x:x[idx],batch),jax.tree.map(lambda x:x[idx],target)
                (_,info),g = jax.value_and_grad(loss,has_aux=True)(p,b,t,mask,multiplier,warm)
                d,ss = opt.update(g,s,p)
                pp = optax.apply_updates(p,d)
                # Warm-up cannot alter the initial actor, even if resumed.
                pp["actor"] = jax.tree.map(lambda old,new:jnp.where(warm,old,new),p["actor"],pp["actor"])
                return (pp,ss),(info,jnp.float32(mask.sum()))
            return jax.lax.cond(mask.any(),update,
                lambda _:((p,s),(jnp.zeros((7,),jnp.float32),jnp.float32(0.))),operand=None)
        (p,s),(info,count) = jax.lax.scan(step,(p,s),(indices,masks))
        return p,s,(info*count[:,None]).sum(0)/jnp.maximum(count.sum(),1.)
    return epoch


def make_audit(settings):
    @jax.jit
    def audit(params,batch):
        mean,ls,_,_ = forward(params,batch.public,batch.context,settings)
        lp = normal_tanh_log_prob(mean,ls,batch.raw)
        return (teacher.masked_mean(teacher.exact_kl(batch.mean,batch.logstd,mean,ls),batch.valid),
                jnp.max(jnp.where(batch.valid,jnp.abs(lp-batch.logprob),0.)))
    return audit
