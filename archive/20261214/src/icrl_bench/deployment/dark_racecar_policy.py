"""Inference runtime for a trained single-episode F1TENTH history policy."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import restored,sha
from icrl_bench.deployment import dark_racecar_io as io
from icrl_bench.context.estimators.native_direct_z import samples,decode
from icrl_bench.rl.networks import GaussianPolicy


class DarkRacecarController:
    """Consume measured observations and completed transitions sequentially.

    The hidden map is held by the evaluator. The runtime has no map,
    simulator state, or privileged context input.
    """

    def __init__(self,contract,model,actor):
        self.contract=contract
        self.model=model
        self.actor=actor
        self.settings=teacher.TaskSettings(**contract["teacher_settings"])
        self.method=contract["method"]
        self.horizon=int(contract["horizon"])
        self.hold=int(contract["hold"])
        self.nfe=int(contract["nfe"])
        self.budget_scale=float(contract["budget_scale"])
        self.stochastic=bool(contract["stochastic"])
        self.pending=None
        self.finished=True
        if self.settings.public_size!=io.OBSERVATION_SIZE+3 or self.settings.action_size!=2:
            raise ValueError("Bundle observation/action layout is incompatible with F1TENTH")
        if self.method not in ("nominal","gaussian","fm","asteroid"):
            raise ValueError("Unsupported history policy")
        jax.config.update("jax_default_matmul_precision","highest")
        dimensions=contract["history"]
        net.WIDTH=dimensions["width"]
        net.HEADS=dimensions["heads"]
        net.LAYERS=dimensions["layers"]
        net.TSTEP_WIDTH=dimensions["tstep_width"]
        net.FF_WIDTH=dimensions["ff_width"]
        net.FF_DROPOUT=0.

        @jax.jit
        def infer(frame,cache,chosen,position,root):
            p=self.model["params"]
            hidden,cache=net.cached_sequence(p["encoder"],self.model["spectral"],
                                             self.model["stats"]["norm"],frame,cache,position)
            sampler_key,actor_key=jax.random.split(jax.random.fold_in(root,position))
            if self.method=="asteroid":
                mean,logstd=GaussianPolicy(2,(128,128),init_log_std=-.5).apply(p["head"],hidden)
            else:
                def fresh():
                    noise=jax.random.normal(sampler_key,(1,1,self.settings.code_size))
                    proposal=samples(p,self.method,hidden,noise,self.nfe)[:,0]
                    return decode(proposal,self.model["stats"])[0]
                chosen=jax.lax.cond(position%self.hold==0,fresh,lambda:chosen)
                mean,logstd=teacher.action_from_code(self.actor,frame[:,:self.settings.public_size],chosen,self.settings)
            raw=mean+jnp.exp(logstd)*jax.random.normal(actor_key,mean.shape) if self.stochastic else mean
            return jnp.tanh(raw)[0],cache,chosen
        self.infer=infer

    def begin(self,initial_budget,root_key):
        """Start a new mission and clear its causal history."""
        value=float(initial_budget)
        key=np.asarray(root_key)
        if not np.isfinite(value) or value<0 or key.shape!=(2,) or key.dtype!=np.uint32:
            raise ValueError("Expected a finite mission budget and explicit uint32[2] RNG key")
        if self.pending is not None or not self.finished:
            raise RuntimeError("Complete the current mission before starting a new one")
        self.initial=self.remaining=value
        self.root=jnp.asarray(key)
        self.position=0
        self.previous=np.zeros(5,np.float32)
        self.chosen=jnp.zeros((1,self.settings.code_size),jnp.float32)
        self.cache=net.init_cache(1,self.horizon)
        self.finished=False

    def propose(self,observation):
        if self.finished or self.pending is not None:
            raise RuntimeError("Begin an active mission or record the pending transition")
        observation=np.asarray(observation,np.float32)
        if observation.shape!=(io.OBSERVATION_SIZE,) or not np.isfinite(observation).all():
            raise ValueError("Expected the measured F1TENTH observation")
        public=np.concatenate((np.clip(observation,-10.,10.),
                               np.clip(np.asarray([self.remaining,self.initial],np.float32)/self.budget_scale,-10.,10.),
                               np.asarray([self.position/self.horizon],np.float32)))
        frame=np.concatenate((public,self.previous))[None]
        action,self.cache,self.chosen=self.infer(frame,self.cache,self.chosen,np.int32(self.position),self.root)
        action=np.asarray(action,np.float32)
        if not np.isfinite(action).all():
            raise RuntimeError("Nonfinite history policy command")
        self.pending=action.copy()
        return action

    def record_transition(self,reward,cost,ended,executed_action=None):
        if self.pending is None:
            raise RuntimeError("No pending action")
        used=self.pending if executed_action is None else np.asarray(executed_action,np.float32)
        if (used.shape!=(2,) or not np.isfinite(used).all() or np.max(np.abs(used))>1.
                or reward not in (0.,1.) or cost not in (0.,1.)):
            raise ValueError("Invalid executed action or virtual-zone event")
        self.remaining-=float(cost)
        self.position+=1
        self.finished=bool(ended or self.position>=self.horizon)
        self.previous=np.concatenate((used,np.asarray((reward,cost,self.finished),np.float32)))
        self.pending=None


def load_bundle(path):
    folder=Path(path).resolve()
    contract=json.loads((folder/"contract.json").read_text())
    if contract.get("task")!="darkracecar" or contract.get("contract_version")!=1:
        raise ValueError("Wrong Dark F1TENTH bundle")
    for name,digest in contract["sha256"].items():
        p=folder/name
        if Path(name).name!=name or p.is_symlink() or sha(p)!=digest:
            raise ValueError("Invalid bundle member")
    model=restored(folder/"history_policy.msgpack")
    actor=restored(folder/"teacher_actor.msgpack") if contract["method"]!="asteroid" else None
    return DarkRacecarController(contract,model,actor),contract
