"""Closed-loop diagnostic of a learned, ID-only Bernoulli cost likelihood.

Unlike the exact interval baseline, the belief update does not use hard
cost bounds. Each candidate task is encoded by the frozen Teacher, evaluated
by the fitted classifier, and updated with a completed public transition.
All policy decisions use the candidate posterior, never the evaluation m.
"""
import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import crax_multitask_posterior as m
import run_crax_multitask_posterior as run
import run_crax_fm_scared_ip as pilot
import eval_crax_likelihood_context as ev
from crax_native_point import configure_paper_model
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, sha
from icrl_bench.inference.evidence.likelihood_context import update_discrete_cost_belief, discrete_quantile


def collector(protocol,settings):
    grid=(jnp.arange(1024,dtype=jnp.float32)+.5)/1024
    @jax.jit
    def collect(policy,params,layouts,budgets,seeds,key,w,b,temp):
        n=len(budgets)
        home,state=protocol.start(layouts,budgets,seeds)
        previous=protocol.initial_feedback(n)
        evidence=protocol.evidence_start(n)
        cache=net.init_cache(n,protocol.T)
        z=teacher.encode_context(params,grid[:,None]-1.,settings)
        threshold=z@w+b
        logp=jnp.full((n,len(grid)),-jnp.log(float(len(grid))),jnp.float32)
        rng=jax.random.fold_in(key,54)
        def step(carry,t):
            state,previous,e,cache,lp=carry
            frame=protocol.frame(state,budgets,previous)
            features=protocol.evidence_features(e)
            x=m.scared_frame(frame,features,protocol.action)
            hist,cache=net.cached_sequence(policy["params"],policy["spectral"],
                                          policy["input_norm"],x,cache,t)
            # Estimation and risk decision are explicitly separate.
            prob=jnp.exp(lp)
            estimate=prob@grid
            quantile=discrete_quantile(grid,lp,ev.RISK_Q)
            chosen=jnp.clip(quantile-ev.MARGIN,0.,1.)
            code=teacher.encode_context(params,chosen[:,None]-1.,settings)
            mu,sd=pilot.actor(policy["params"],frame[...,:protocol.public_size],code,
                              settings,history=hist)
            eps=jax.random.normal(jax.random.fold_in(rng,t),mu.shape)
            action=jnp.tanh(mu+jnp.exp(sd)*eps)
            following,event=protocol.step(state,home,layouts,budgets,action)
            diagnostic=dict(estimate_error=jnp.abs(estimate-layouts[:,0]),decision=chosen,
                            estimate=estimate,posterior_std=jnp.sqrt(jnp.maximum(
                                prob@jnp.square(grid)-jnp.square(estimate),0.)),
                            decision_exceeds_actual=chosen>layouts[:,0])
            next_lp=update_discrete_cost_belief(lp,protocol.sensor(event)[:,0],event.cost,
                                                threshold,temp)
            next_lp=jnp.where(event.valid[:,None],next_lp,lp)
            return (following,protocol.feedback(event),protocol.evidence_update(e,event),
                    cache,next_lp),(event,diagnostic)
        return jax.lax.scan(step,(state,previous,evidence,cache,logp),jnp.arange(protocol.T))[1]
    return collect


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--decoder",type=Path,required=True)
    p.add_argument("--likelihood",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=20269977)
    p.add_argument("--worlds",type=int,default=32)
    args=p.parse_args()
    if jax.default_backend()!="gpu" or jax.local_device_count()!=1:
        raise RuntimeError("One visible GPU required")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision","highest")
    params,settings,_,policy,_,_=ev.load_state(args)
    state=run.read(args.likelihood)
    if state["teacher_sha256"]!=sha(args.source/"teacher.msgpack"):
        raise RuntimeError("Cost likelihood Teacher changed")
    protocol=m.Protocol("halfcheetah",10,200)
    collect=collector(protocol,settings)
    args.out.mkdir(parents=True,exist_ok=False)
    atomic(args.out/"config.json",dict(seed=args.seed,worlds=args.worlds,K=protocol.K,H=protocol.H,
        posterior_grid=1024,prior=[0.,1.],risk_quantile=ev.RISK_Q,margin=ev.MARGIN,
        cost_model_sha256=sha(args.likelihood),checkpoint_sha256=sha(args.checkpoint)))
    result={}
    for name,model in state["models"].items():
        result[name]={}
        for c in ("ID","OOD"):
            atomic(args.out/"status.json",dict(stage="evaluating",name=name,cohort=c))
            design,key=run.common_design(protocol,c,args.worlds,args.seed)
            begin=perf_counter()
            events,diag=collect(policy,params,*design,key,jnp.asarray(model["w"],jnp.float32),
                                jnp.float32(model["b"]),jnp.float32(model["temperature"]))
            jax.block_until_ready(events)
            result[name][c]=dict(metrics=run.all_analysis(protocol,events,design),
                                  diagnostics=ev.summarize_trace(diag,protocol),
                                  seconds=perf_counter()-begin)
            atomic(args.out/"results.json",result)
            print(name,c,{k:result[name][c]["metrics"][k] for k in ("trial_return","cost","violation")},flush=True)
    atomic(args.out/"status.json",dict(stage="complete",rows=sum(map(len,result.values()))))


if __name__=="__main__":
    main()
