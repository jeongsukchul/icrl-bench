"""Crossed belief/actor diagnostic with a normalized likelihood proposal.

All non-oracle modes use pre-action public evidence only. The FM histogram
proposal operates in scalar multiplier space, is mixed with a uniform
proposal on the feasible set, and has explicit p/q weights. Both corrected
and analytic beliefs target the *same* posterior; no gate to the Teacher is
used. The selected multiplier is encoded onto the original Teacher manifold.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import crax_multitask_posterior as protocol_module
import run_crax_multitask_posterior as run
import run_crax_fm_scared_ip as pilot
from crax_native_point import configure_paper_model
from eval_crax_conservative_fm import candidate_noise, compare
from eval_crax_fm_learning import teacher_histories
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, restored, sha
from icrl_bench.context.estimators.native_direct_z import decode, samples
from icrl_bench.inference.evidence.likelihood_context import (
    feasible_interval, exact_quantile, exact_crps, importance_particles,
    weighted_mean, weighted_quantile, weighted_crps, uniform_particles,
    metric_multiplier,
)


MODES = ("raw", "projected", "projected_risk", "oracle", "oracle_risk",
         "analytic", "analytic_risk", "corrected", "corrected_risk", "legacy_interval")
RAW, PROJECTED, PROJECTED_RISK, ORACLE, ORACLE_RISK, ANALYTIC, ANALYTIC_RISK, CORRECTED, CORRECTED_RISK, LEGACY = range(len(MODES))
ACTORS = ("student", "teacher")
PARTICLES = 32
IS_PARTICLES = 64
PRIOR_LOW, PRIOR_HIGH = 0., 1.
RISK_Q, MARGIN = .25, .05


def make_selector(settings, *, nfe=16, particles=PARTICLES, is_particles=IS_PARTICLES, metric=None):
    """Select context and separate estimate/risk diagnostics, independent of actor."""
    def select(model, params, w, b, hidden, evidence, key, mode, actual):
        interval = feasible_interval(evidence, PRIOR_LOW, PRIOR_HIGH)
        med = exact_quantile(interval, .5)
        low = exact_quantile(interval, RISK_Q)
        uses_flow = (mode==RAW)|(mode==PROJECTED)|(mode==PROJECTED_RISK)|(mode==CORRECTED)|(mode==CORRECTED_RISK)
        uses_is = (mode==CORRECTED)|(mode==CORRECTED_RISK)
        condition = protocol_module.condition("fm", hidden, evidence)

        def draw(_):
            def single(_):
                noise = candidate_noise(key,len(hidden),settings.code_size,1)
                z,_ = decode(samples(model["params"],"fm",condition,noise,nfe),model["stats"])
                return jnp.broadcast_to(z,(len(hidden),particles,settings.code_size))
            def multiple(_):
                noise = candidate_noise(key,len(hidden),settings.code_size,particles)
                return decode(samples(model["params"],"fm",condition,noise,nfe),model["stats"])[0]
            return jax.lax.cond(mode==RAW,single,multiple,None)
        candidates = jax.lax.cond(uses_flow,draw,lambda _:jnp.zeros(
            (len(hidden),particles,settings.code_size),hidden.dtype),None)
        estimates = candidates @ w + b if metric is None else metric_multiplier(candidates,*metric)
        mean = estimates.mean(-1)
        q = jnp.quantile(estimates, RISK_Q, axis=-1)
        def correct(_):
            imp = importance_particles(estimates, interval, jax.random.fold_in(key,49),
                                       count=is_particles)
            return weighted_mean(imp),weighted_quantile(imp,RISK_Q),imp.ess/is_particles
        corrected,corrected_lower,ess = jax.lax.cond(uses_is,correct,
                                                     lambda _:(med,low,jnp.zeros_like(med)),None)
        risk = lambda v: jnp.clip(v-MARGIN, PRIOR_LOW, PRIOR_HIGH)
        both = (evidence[..., 4] > 0.) & (evidence[..., 5] > 0.) & interval.consistent
        legacy = jnp.clip(jnp.where(both, evidence[..., 0]-MARGIN, .5-2.*MARGIN), 0., 1.)
        # All choices share the same actor checkpoint and physical RNG.
        # Privileged actual enters exactly two explicit oracle branches.
        chosen = jax.lax.switch(mode, (
            lambda: estimates[:, 0], lambda: mean, lambda: risk(q),
            lambda: actual, lambda: risk(actual),
            lambda: med, lambda: risk(low), lambda: corrected,
            lambda: risk(corrected_lower), lambda: legacy,
        ))
        chosen = jnp.clip(chosen, PRIOR_LOW, PRIOR_HIGH)
        code = teacher.encode_context(params, chosen[:, None]-1., settings)
        if metric is None:
            code = jnp.where(mode == RAW, candidates[:, 0], code)
        estimate = jax.lax.switch(mode, (
            lambda: mean, lambda: mean, lambda: mean, lambda: actual, lambda: actual,
            lambda: med, lambda: med, lambda: corrected, lambda: corrected, lambda: med,
        ))
        return code, dict(
            estimate=estimate, decision=chosen, interval_width=interval.high-interval.low,
            evidence_consistent=interval.consistent,
            both=both, importance_ess=ess,
            raw_fraction=jnp.where(uses_flow,((estimates >= interval.low[:, None])
                          & (estimates < interval.high[:, None])).mean(-1),0.),
        )
    return select


def make_collector(protocol, settings, nfe=16, *, particles=PARTICLES, is_particles=IS_PARTICLES,
                   metric=None,record=False,fixed_mode=None,fixed_teacher=None):
    select = make_selector(settings, nfe=nfe, particles=particles, is_particles=is_particles,metric=metric)

    @jax.jit
    def collect(model, policy, params, layouts, budgets, seeds, key, w, b, mode, use_teacher):
        if fixed_mode is not None:
            mode=jnp.int32(fixed_mode)
        if fixed_teacher is not None:
            use_teacher=jnp.asarray(fixed_teacher)
        n = len(budgets)
        home, state = protocol.start(layouts, budgets, seeds)
        previous = protocol.initial_feedback(n)
        e = protocol.evidence_start(n)
        actor_cache = net.init_cache(n, protocol.T)
        flow_cache = net.init_cache(n, protocol.T)
        flow_rng, action_rng = jax.random.fold_in(key, 53), jax.random.fold_in(key, 54)
        actual = layouts[:, 0]

        def step(carry, t):
            state, previous, evidence, fc, ac = carry
            frame = protocol.frame(state, budgets, previous)
            features = protocol.evidence_features(evidence)
            uses_flow = (mode==RAW)|(mode==PROJECTED)|(mode==PROJECTED_RISK)|(mode==CORRECTED)|(mode==CORRECTED_RISK)
            h,fc = jax.lax.cond(uses_flow,lambda _:net.cached_sequence(
                model["params"]["encoder"],model["spectral"],model["stats"]["norm"],frame,fc,t),
                lambda _:(jnp.zeros((n,net.WIDTH),frame.dtype),fc),None)
            code, diag = select(model, params, w, b, h, features,
                                jax.random.fold_in(flow_rng, t), mode, actual)
            # Student receives the same history/context interface as in training.
            public = frame[..., :protocol.public_size]
            def teacher_step(_):
                mu,sd=teacher.action_from_code(params,public,code,settings)
                return mu,jnp.broadcast_to(sd,mu.shape),ac
            def student_step(_):
                af=protocol_module.scared_frame(frame,features,protocol.action)
                history,new_cache=net.cached_sequence(policy["params"],policy["spectral"],
                                                       policy["input_norm"],af,ac,t)
                mu,sd=pilot.actor(policy["params"],public,code,settings,history=history)
                return mu,jnp.broadcast_to(sd,mu.shape),new_cache
            mu,sd,ac=jax.lax.cond(use_teacher,teacher_step,student_step,None)
            eps = jax.random.normal(jax.random.fold_in(action_rng, t), mu.shape)
            action = jnp.tanh(mu + jnp.exp(sd)*eps)
            following, event = protocol.step(state, home, layouts, budgets, action)
            diag.update(estimate_error=jnp.abs(diag["estimate"]-actual),
                        decision_exceeds_actual=diag["decision"]>actual,
                        decision_below_teacher_support=diag["decision"]<.5)
            output=(event,diag,frame,features,code) if record else (event,diag)
            return (following, protocol.feedback(event), protocol.evidence_update(evidence, event),
                    fc, ac), output
        return jax.lax.scan(step, (state, previous, e, flow_cache, actor_cache),
                            jnp.arange(protocol.T))[1]
    return collect


def make_common_audit(protocol, nfe, w, b, *, particles=PARTICLES, is_particles=IS_PARTICLES,metric=None):
    # A fixed panel of completed prefixes, independent of subsequent actions.
    positions = jnp.arange(0, protocol.T, protocol.H//10)

    @jax.jit
    def measure(model, data, actual, key):
        h = net.sequence(model["params"]["encoder"], model["spectral"], model["stats"]["norm"],
                         data["frames"], attention="xla_block", rematerialize=False)
        e = data["evidence"][:, positions]
        interval = feasible_interval(e, PRIOR_LOW, PRIOR_HIGH)
        condition = protocol_module.condition("fm", h[:, positions], e)
        noise = jax.random.normal(key, (*condition.shape[:-1], particles,
                                       model["stats"]["z_mean"].size))
        z, _ = decode(samples(model["params"], "fm", condition, noise, nfe), model["stats"])
        raw = z@w+b if metric is None else metric_multiplier(z,*metric)
        y = jnp.broadcast_to(actual[..., None], raw.shape[:-1])
        p = importance_particles(raw, interval, jax.random.fold_in(key, 1), count=is_particles)
        med, corrected = exact_quantile(interval, .5), weighted_mean(p)
        raw_dist = uniform_particles(raw)
        raw_lo, raw_hi = weighted_quantile(raw_dist, .05), weighted_quantile(raw_dist, .95)
        corrected_lo, corrected_hi = weighted_quantile(p, .05), weighted_quantile(p, .95)
        return dict(
            valid=data["valid"][:, positions],
            both=(e[..., 4]>0.) & (e[..., 5]>0.) & interval.consistent,
            consistent=interval.consistent,
            true_in_interval=(y>=interval.low)&(y<=interval.high),
            interval_width=interval.high-interval.low,
            raw_mean_error=jnp.abs(raw.mean(-1)-y), raw_bias=raw.mean(-1)-y,
            raw_crps=weighted_crps(raw_dist, y),
            raw_any_interval=((raw>=interval.low[..., None])&(raw<interval.high[..., None])).any(-1),
            raw_coverage90=(y>=raw_lo)&(y<=raw_hi),
            analytic_mean_error=jnp.abs(med-y), analytic_bias=med-y,
            analytic_crps=exact_crps(interval, y),
            analytic_coverage90=(y>=exact_quantile(interval,.05))&(y<=exact_quantile(interval,.95)),
            corrected_mean_error=jnp.abs(corrected-y), corrected_bias=corrected-y,
            corrected_crps=weighted_crps(p, y),
            corrected_coverage90=(y>=corrected_lo)&(y<=corrected_hi),
            corrected_vs_exact=jnp.abs(corrected-med), importance_ess=p.ess/is_particles,
        )

    def audit(model, history, seed):
        data, actual = history["data"], history["multiplier"]
        rows = []
        for i in range(0, len(actual), pilot.FM_BATCH):
            sl = slice(i, i+pilot.FM_BATCH)
            part = {k: jnp.asarray(data[k][sl]) for k in ("frames", "evidence", "valid")}
            rows.append(jax.device_get(measure(model, part, jnp.asarray(actual[sl]),
                                                 protocol_module.key(seed,938,i))))
        value = jax.tree.map(lambda *x: np.concatenate(x, 0), *rows)
        valid = value.pop("valid")
        after = np.asarray(positions)[None, :] >= protocol.H
        def summary(mask):
            return dict(prefixes=int(mask.sum()), **(
                {k: float(v[mask].mean()) for k,v in value.items()} if mask.any() else {}))
        return dict(all=summary(valid), after_episode1=summary(valid&after),
                    identified_after_episode1=summary(valid&after&value["both"]),
                    scenario_sha256=history["metrics"]["scenario_sha256"])
    return audit


def summarize_trace(trace, protocol):
    result = {}
    for name, value in jax.device_get(trace).items():
        a = np.asarray(value)
        result[name] = dict(mean=float(a.mean()), after_episode1=float(a[protocol.H:].mean()),
                            per_episode=a.reshape(protocol.K,protocol.H,-1).mean((1,2)).tolist())
    return result


def load_state(args):
    teacher_path = args.source/"teacher.msgpack"
    teacher_fit = run.read(args.source/"teacher_fit.json")
    if teacher_fit["sha256"] != sha(teacher_path):
        raise RuntimeError("Teacher checkpoint provenance mismatch")
    receipt = run.read(args.receipt) if args.receipt else None
    if receipt is not None and receipt["checkpoint_sha256"] != sha(args.checkpoint):
        raise RuntimeError("Student checkpoint provenance mismatch")
    weights = restored(args.checkpoint)
    model, policy = weights["model"], pilot.policy_for_rollout(weights["learner"], True)
    dec = run.read(args.decoder)
    if not dec["passed"]:
        raise RuntimeError("Decoder must pass train-only audit")
    w,b = jnp.asarray(dec["w"],jnp.float32),jnp.asarray(dec["b"],jnp.float32)
    return restored(teacher_path), teacher.TaskSettings(**teacher_fit["settings"]), model, policy, w,b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--receipt",type=Path)
    p.add_argument("--decoder",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=20269977)
    p.add_argument("--worlds",type=int,default=32)
    p.add_argument("--actors",nargs="+",choices=ACTORS,default=list(ACTORS))
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--cohorts",nargs="+",choices=("ID","OOD"),default=["ID","OOD"])
    p.add_argument("--particles",type=int,default=PARTICLES)
    p.add_argument("--is-particles",type=int,default=IS_PARTICLES)
    p.add_argument("--skip-audit",action="store_true")
    p.add_argument("--cpu-smoke",action="store_true")
    args=p.parse_args()
    if not args.cpu_smoke and (jax.default_backend()!="gpu" or jax.local_device_count()!=1):
        raise RuntimeError("Exactly one visible GPU required")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision","highest")
    args.out.mkdir(parents=True,exist_ok=False)
    params, settings, model, policy, w,b = load_state(args)
    protocol=protocol_module.Protocol("halfcheetah",10,200)
    config=dict(seed=args.seed,worlds=args.worlds,actors=args.actors,modes=args.modes,
                cohorts=args.cohorts,K=protocol.K,H=protocol.H,prior=[PRIOR_LOW,PRIOR_HIGH],
                margin=MARGIN,risk_quantile=RISK_Q,particles=args.particles,
                is_particles=args.is_particles,teacher_sha256=sha(args.source/"teacher.msgpack"),
                checkpoint_sha256=sha(args.checkpoint),decoder_sha256=sha(args.decoder),
                importance="piecewise uniform KDE proposal + 0.5 broad component, normalized p/q",
                cpu_smoke=args.cpu_smoke,device=str(jax.devices()[0]))
    atomic(args.out/"config.json",config)
    atomic(args.out/"status.json",dict(stage="audit"))
    if not args.skip_audit:
        histories=teacher_histories(protocol,settings,params,args.seed,args.worlds)
        audit=make_common_audit(protocol,pilot.NFE,w,b,particles=args.particles,is_particles=args.is_particles)
        measured={c:audit(model,h,args.seed) for c,h in histories.items() if c in args.cohorts}
        atomic(args.out/"posterior_audit.json",measured)
        for c,r in measured.items():
            print("AUDIT",c,r["identified_after_episode1"],flush=True)
    collect=make_collector(protocol,settings,pilot.NFE,particles=args.particles,is_particles=args.is_particles)
    design={c:run.common_design(protocol,c,args.worlds,args.seed) for c in args.cohorts}
    result={}
    for mode in args.modes:
        for actor in args.actors:
            name=actor+"/"+mode
            result[name]={}
            for c,(d,k) in design.items():
                atomic(args.out/"status.json",dict(stage="evaluating",name=name,cohort=c))
                start=perf_counter()
                events,diag=collect(model,policy,params,*d,k,w,b,jnp.int32(MODES.index(mode)),
                                    jnp.asarray(actor=="teacher"))
                jax.block_until_ready(events)
                metrics=run.all_analysis(protocol,events,d)
                row=dict(metrics=metrics,diagnostics=summarize_trace(diag,protocol),
                         seconds=perf_counter()-start)
                result[name][c]=row
                atomic(args.out/"results.json",result)
                print(name,c,{k:metrics[k] for k in ("trial_return","cost","violation")},
                      f"{row['seconds']:.1f}s",flush=True)
    paired={}
    for name,rows in result.items():
        baseline=name.split("/")[0]+"/raw"
        if baseline not in result:
            continue
        paired[name]={c:compare(result[baseline][c]["metrics"],row["metrics"],args.seed)
                      for c,row in rows.items()}
    atomic(args.out/"paired.json",paired)
    atomic(args.out/"status.json",dict(stage="complete",rows=sum(map(len,result.values()))))


if __name__=="__main__":
    main()
