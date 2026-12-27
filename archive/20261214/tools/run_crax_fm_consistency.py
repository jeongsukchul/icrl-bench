"""Paired FM consistency x Student Teacher-KL study with bounded artifacts.

All four online arms inherit the SAME 1M-transition Student/replay checkpoint.
Before branching, the two FM variants get the same extra training-only replay
updates. The online learner consumes exactly the original replay batches, but
re-encodes only the groups that those batches actually use.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from time import perf_counter

from flax.serialization import from_bytes, to_bytes
import jax
import jax.numpy as jnp
import numpy as np
import optax

import crax_multitask_posterior as posterior
import run_crax_fm_scared_ip as pilot
import run_crax_multitask_posterior as run
import continue_crax_fm_scared_ip as old
import eval_crax_fm_learning as evaluation
from crax_native_point import configure_paper_model
from eval_crax_ood_adaptation import make_scared_collector
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import learner as scared
from icrl_bench.artifacts import atomic, durable_bytes, restored, sha


ARMS = ("control", "fm_consistency", "teacher_kl", "both")
CALIBRATION = ("control", "fm_consistency")
METRICS = ("trial_return", "cost", "violation")
DEV_SEED = 20269834
FRESH_SEED = 20269977
MILESTONES = (1_040_000, 1_400_000, 2_000_000, 3_000_000, 4_000_000, 5_040_000,
              7_000_000, 10_000_000)


def finite(info):
    result = {k: float(x) for k, x in jax.device_get(info).items()}
    if not np.isfinite(list(result.values())).all():
        raise RuntimeError(f"Nonfinite metrics: {result}")
    return result


def write_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def status(out, stage, **info):
    row = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **info)
    atomic(out/"status.json", row)
    print(json.dumps(row, allow_nan=False), flush=True)


def checked_state(path, receipt, template):
    if sha(path) != receipt["checkpoint_sha256"]:
        raise RuntimeError(f"Checkpoint hash mismatch: {path}")
    return jax.tree.map(jnp.asarray, from_bytes(template, path.read_bytes()))


def optimizer_counts(state):
    return (int(state["fm_optimizer"][1][0].count),
            int(state["learner"]["optimizer"].count),
            int(state["learner"]["dual_optimizer"].count))


def save_state(path, state, **extra):
    durable_bytes(path, to_bytes(state))
    return dict(checkpoint_sha256=sha(path), optimizer_counts=optimizer_counts(state), **extra)


def check_counts(state, fm, rl):
    if optimizer_counts(state) != (fm, rl, rl):
        raise RuntimeError(f"Optimizer ledger mismatch: {optimizer_counts(state)} != {(fm,rl,rl)}")


def inherit_replay(args, protocol, seed, worlds, start_round):
    """Read and verify the original control data, never an evaluation task."""
    prefix = []
    receipts = []
    decisions = worlds * protocol.T
    for n in range(1, start_round+1):
        design = run.pack_scenario(protocol.scenarios(seed, old.TRAIN_STREAM, worlds, "train", n-1))
        if n == 1:
            path = args.pilot/"shared_replay_round_01.npz"
            stamp = run.read(args.pilot/"shared_replay.json")
            if stamp["design"]["sha256"] != design["sha256"]:
                raise RuntimeError("Inherited first trial scenarios differ")
            # The early pilot receipt records the shared design; add the
            # immutable file digest to this experiment's own input ledger.
            digest = sha(path)
        else:
            path = old.entry_path(args.archive, "control", n, "replay")
            stamp = run.read(old.entry_path(args.archive, "control", n, "collection"))
            old.verify_collection(path, stamp, design, decisions)
            digest = stamp["replay_sha256"]
        data = old.load_replay(path, worlds, protocol.T)
        prefix.append(data)
        receipts.append(dict(round=n, replay_sha256=digest, scenario_sha256=design["sha256"],
                             transitions=int(data["valid"].sum())))
    arrays = jax.tree.map(lambda *parts: np.concatenate(parts, axis=0), *prefix)
    if not arrays["valid"].all() or int(arrays["valid"].sum()) != start_round*decisions:
        raise RuntimeError("Incomplete shared training replay")
    return arrays, receipts


@jax.jit
def replay_indices(count, key):
    return jax.random.randint(key, (pilot.RL_BATCH,), 0, count)


@jax.jit
def batch_from_indices(raw, ids, context):
    fields = ("action", "reward", "cost", "ended", "trial_done", "valid", "budget", "frames", "evidence")
    return pilot.learner_batch({name: raw[name][ids] for name in fields}, context, transformer=True)


def lazy_contexts(raw, model, count, ids, encode, seed):
    """Same original group/PRNG/partial-group shape, only for sampled trials."""
    host_ids = np.asarray(jax.device_get(ids), dtype=np.int32)
    if np.any(host_ids < 0) or np.any(host_ids >= count):
        raise RuntimeError("Replay index outside filled rows")
    size = pilot.FM_BATCH
    groups = np.unique((host_ids//size)*size)
    pieces = []
    for first in groups:
        first = int(first)
        length = min(size, count-first)
        x, evidence = old.feature_block(raw, jnp.int32(first), length)
        code = encode(model, x, evidence, posterior.key(seed, 847, first))
        # Padding is AFTER encoding to keep the original partial-group RNG.
        pieces.append(jnp.pad(code, ((0, size-length), (0, 1), (0, 0))))
    compact = jnp.concatenate(pieces, axis=0)
    index = np.searchsorted(groups, (host_ids//size)*size)*size + host_ids%size
    return compact[jnp.asarray(index, jnp.int32)], len(groups)


def verify_lazy(raw, model, count, ids, lazy, encode, seed):
    blocks = []
    for first in range(0, count, pilot.FM_BATCH):
        length = min(pilot.FM_BATCH, count-first)
        x, ev = old.feature_block(raw, jnp.int32(first), length)
        z = encode(model, x, ev, posterior.key(seed, 847, first))
        blocks.append(jnp.pad(z, ((0,0), (0,1), (0,0))))
    original = jnp.concatenate(blocks, axis=0)[ids]
    error = float(jnp.max(jnp.abs(original-lazy)))
    if error > 1e-7:
        raise RuntimeError(f"Lazy re-encoding changed original replay contexts: {error}")
    return dict(max_absolute_error=error, exact=bool(jnp.array_equal(original,lazy)),
                trials=count, batches=int(ids.shape[0]))


def make_study(args):
    if jax.default_backend() != "gpu" or jax.local_device_count() != 1:
        raise RuntimeError("Assign exactly one GPU per study worker")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision", "highest")
    archived = run.read(args.archive/"config.json")
    meta = run.read(args.pilot/"protocol.json")
    seed = meta["seed"]
    teacher_params, settings, initial_fm, warm = pilot.load_warm_start(args.source)
    if warm != archived["inherited_teacher_and_fm"] or warm != meta["warm_start"]:
        raise RuntimeError("Mismatched Teacher/adapter provenance")
    protocol = posterior.Protocol("halfcheetah", pilot.EPISODES, pilot.HORIZON)
    learner_settings = scared.Settings(**meta["learner_settings"])
    if learner_settings.precomputed or learner_settings.context_size != settings.public_size+settings.code_size:
        raise RuntimeError("Expected the Transformer Student")
    worlds, fm_updates, rl_updates = (meta[k] for k in (
        "train_worlds", "fm_updates_per_round", "scared_updates_per_round"))
    per_round = worlds*protocol.T
    start_round, remainder = divmod(args.start_student_transitions, per_round)
    final_round, left = divmod(args.student_transitions, per_round)
    if remainder or left or start_round < 2 or final_round <= start_round:
        raise ValueError("Start/end budgets must be complete replay rounds")
    start_path = old.entry_path(args.archive, "control", start_round, "checkpoint")
    start_stamp = run.read(old.entry_path(args.archive, "control", start_round, "commit"))
    if start_stamp["student_transitions"] != args.start_student_transitions:
        raise RuntimeError("Wrong common start checkpoint")
    fm_opt = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(3e-4, weight_decay=1e-5))
    initial_rl = pilot.initial_learner(protocol, settings, teacher_params, posterior.key(seed,812), True)
    template = dict(model=initial_fm, learner=initial_rl, fm_optimizer=fm_opt.init(initial_fm["params"]))
    base = checked_state(start_path, start_stamp, template)
    check_counts(base,start_round*fm_updates,start_round*rl_updates)
    prefix, input_receipts = inherit_replay(args,protocol,seed,worlds,start_round)
    decoder = run.read(args.decoder)
    if not decoder["passed"]:
        raise RuntimeError("Unvalidated training-only decoder")
    w,b = jnp.asarray(decoder["w"],jnp.float32),jnp.asarray(decoder["b"],jnp.float32)
    predictor_stamp = run.read(args.pilot/"predictor.json")
    if sha(args.pilot/"predictor.msgpack") != predictor_stamp["sha256"]:
        raise RuntimeError("Predictor receipt mismatch")
    predictor = restored(args.pilot/"predictor.msgpack")
    reward_stats = tuple(predictor_stamp["reward_stats"])
    attention = args.fm_attention or meta["fm_attention"]
    reg_step = pilot.fm_update(fm_opt,attention,settings.public_size,consistency_decoder=(w,b))
    encode = pilot.featurizer(settings.public_size)

    @jax.jit
    def update_scared(state, batch, key, weight):
        context = batch.context[:, :-1]
        public,z = context[..., :settings.public_size], context[..., settings.public_size:]
        mean,std = teacher.action_from_code(teacher_params,public,z,settings)
        reference = (mean,jnp.broadcast_to(std,mean.shape))
        return scared.learner_step(state,batch,key,learner_settings,microbatch=old.MICROBATCH,
                                   normalize_final_frame=False,teacher_reference=reference,
                                   teacher_kl_weight=weight)

    collect = posterior.adapter_collector(protocol,settings,"fm","step",1,pilot.NFE,actor=pilot.actor,
                                          actor_history=True)
    rollout = evaluation.make_collector(protocol,settings,pilot.NFE)
    audit = evaluation.make_posterior_audit(protocol,pilot.NFE,w,b)
    _,probe,tau = run.dummy(settings)
    milestones = sorted({x//per_round for x in MILESTONES if args.start_student_transitions<x<=args.student_transitions
                         and x%per_round==0} | {final_round,start_round+1})
    spec = dict(task=protocol.name,seed=seed,episodes=protocol.K,horizon=protocol.H,nfe=pilot.NFE,
        inherited_teacher_and_fm=warm,learner_settings=meta["learner_settings"],
        common_start_transitions=args.start_student_transitions,common_start_sha256=start_stamp["checkpoint_sha256"],
        inherited_replay=input_receipts,shared_auxiliary_predictor_transitions=meta["n_new_predictor_transitions"],
        target_student_transitions_per_arm=args.student_transitions,collection_worlds_per_round=worlds,
        transitions_per_round=per_round,fm_updates_per_round=fm_updates,scared_updates_per_round=rl_updates,
        fm_batch=pilot.FM_BATCH,scared_batch=pilot.RL_BATCH,offline_fm_updates=args.offline_updates,
        offline_fm_presentations=args.offline_updates*pilot.FM_BATCH*protocol.T,
        online_utd=(fm_updates*pilot.FM_BATCH+rl_updates*pilot.RL_BATCH)*protocol.T/per_round,
        consistency=dict(reduction="per_particle",temperature=.02,tolerance=.01,
                         weight_rule="clamp .2*median(train FM encoder grad norm / consistency encoder grad norm), .005..1"),
        teacher_kl=dict(weight=args.teacher_kl,normalization="mean per action and gamma; same inferred z"),
        teacher_std=np.exp(np.asarray(teacher_params["actor"]["params"]["log_std"])).tolist(),
        fm_attention=attention,decoder_sha256=sha(args.decoder),predictor_sha256=predictor_stamp["sha256"],
        milestones=[n*per_round for n in milestones],dev_seed=args.dev_seed,fresh_seed=args.fresh_seed,
        eval_worlds=args.eval_worlds,arms=list(args.arms),fixed_projection_margin=.05,
        checkpoint_retention="all milestones plus latest; all new replay+receipts retained",
        device=jax.devices()[0].device_kind)
    run.config(args.out,spec)
    return locals()


def calibration(args,s):
    out = args.out/"calibration"
    out.mkdir(parents=True,exist_ok=True)
    base,raw = s["base"],jax.tree.map(jnp.asarray,s["prefix"])
    if (out/"weight.json").exists():
        weight = run.read(out/"weight.json")["weight"]
    else:
        status(args.out,"calibrating_gradient_scale")
        measure = pilot.fm_gradient_balance(s["attention"],s["settings"].public_size,(s["w"],s["b"]))
        balance=[]
        for i in range(4):
            part=old.fm_batch(raw,jnp.int32(len(raw["valid"])),posterior.key(s["seed"],925,i))
            balance.append(finite(measure(base["model"],part,s["predictor"],s["reward_stats"],
                                          posterior.key(s["seed"],926,i))))
        ratio=np.median([x["fm_encoder_norm"]/max(x["consistency_encoder_norm"],1e-8) for x in balance])
        weight=float(np.clip(.2*ratio,.005,1.))
        atomic(out/"weight.json",dict(weight=weight,gradient_balance=balance,target_ratio=.2,
                                      source="common training replay only"))
    histories=evaluation.teacher_histories(s["protocol"],s["settings"],s["teacher_params"],
                                            args.dev_seed,args.eval_worlds)
    atomic(out/"teacher_history_receipt.json",{c:h["metrics"] for c,h in histories.items()})

    def measure_model(name,n,state):
        path=out/name/f"audit-{n:04d}.json"
        if not path.exists():
            measured={c:s["audit"](state["model"],h,args.dev_seed) for c,h in histories.items()}
            atomic(path,dict(steps=n,metrics=measured))
            print("Calibration audit",name,n,{c:d["identified_after_episode1"] for c,d in measured.items()},flush=True)

    states,counts={},{}
    points=sorted({0,min(256,args.offline_updates),args.offline_updates})
    for name in CALIBRATION:
        folder=out/name
        folder.mkdir(parents=True,exist_ok=True)
        available=[n for n in points if (folder/f"commit-{n:04d}.json").exists()]
        last=max(available,default=0)
        if available:
            path=folder/f"checkpoint-{last:04d}.msgpack"
            states[name]=checked_state(path,run.read(folder/f"commit-{last:04d}.json"),s["template"])
        else:
            states[name]=base
            receipt=save_state(folder/"checkpoint-0000.msgpack",base,updates=0)
            atomic(folder/"commit-0000.json",receipt)
        check_counts(states[name],s["start_round"]*s["fm_updates"]+last,s["start_round"]*s["rl_updates"])
        counts[name]=last
        measure_model(name,last,states[name])

    start=perf_counter()
    for i in range(min(counts.values()),args.offline_updates):
        part=old.fm_batch(raw,jnp.int32(len(raw["valid"])),posterior.key(s["seed"],927,i))
        for name in CALIBRATION:
            if counts[name]>i:
                continue
            current=states[name]
            model,opt,info=s["reg_step"](current["model"],current["fm_optimizer"],part,
                                          s["predictor"],s["reward_stats"],jnp.float32(0.),
                                          posterior.key(s["seed"],928,i),
                                          jnp.float32(weight if name=="fm_consistency" else 0.))
            states[name]=dict(model=model,fm_optimizer=opt,learner=current["learner"])
            counts[name]=i+1
            if (i+1)%32==0 or i+1 in points:
                values=finite(info)
                write_jsonl(out/name/"metrics.jsonl",dict(updates=i+1,**values))
                status(args.out,"calibrating_fm",updates=counts,target=args.offline_updates,
                       variant=name,seconds=perf_counter()-start,**values)
            if i+1 in points:
                path=out/name/f"checkpoint-{i+1:04d}.msgpack"
                receipt=save_state(path,states[name],updates=i+1)
                atomic(out/name/f"commit-{i+1:04d}.json",receipt)
                measure_model(name,i+1,states[name])
    finals={}
    for name in CALIBRATION:
        n=args.offline_updates
        path=out/name/f"checkpoint-{n:04d}.msgpack"
        stamp=run.read(out/name/f"commit-{n:04d}.json")
        state=checked_state(path,stamp,s["template"])
        check_counts(state,s["start_round"]*s["fm_updates"]+n,s["start_round"]*s["rl_updates"])
        finals[name]=state
    atomic(out/"complete.json",dict(updates_per_variant=args.offline_updates,weight=weight,
                                   variants={n:run.read(out/n/f"commit-{args.offline_updates:04d}.json")
                                             for n in CALIBRATION}))
    status(args.out,"calibration_complete",weight=weight,student_transitions=args.start_student_transitions)
    return finals,weight,histories


def calibrated_states(args,s):
    out=args.out/"calibration"
    receipt=run.read(out/"complete.json")
    n=args.offline_updates
    if receipt["updates_per_variant"]!=n:
        raise RuntimeError("Partial calibration")
    states={}
    for name in CALIBRATION:
        path=out/name/f"checkpoint-{n:04d}.msgpack"
        state=checked_state(path,receipt["variants"][name],s["template"])
        check_counts(state,s["start_round"]*s["fm_updates"]+n,s["start_round"]*s["rl_updates"])
        states[name]=state
    return states,receipt["weight"]


def online(args,s):
    initial,beta=calibrated_states(args,s)
    protocol,seed,worlds=s["protocol"],s["seed"],s["worlds"]
    per_round,start_round,final_round=s["per_round"],s["start_round"],s["final_round"]
    fm_updates,rl_updates=s["fm_updates"],s["rl_updates"]
    arms={}
    calibration_for=lambda name:"fm_consistency" if name in ("fm_consistency","both") else "control"
    kl_for=lambda name:args.teacher_kl if name in ("teacher_kl","both") else 0.
    capacity=worlds*final_round
    common=jax.tree.map(jnp.asarray,s["prefix"])

    def announce(stage,**details):
        status(args.out,stage,arms={name:dict(round=a["round"],student_transitions=a["round"]*per_round)
                                  for name,a in arms.items()},
               target=args.student_transitions,**details)

    def path(name,n,kind):
        return old.entry_path(args.out,name,n,kind)

    def designs(n):
        return protocol.scenarios(seed,old.TRAIN_STREAM,worlds,"train",n-1)

    for name in args.arms:
        raw=jax.tree.map(lambda x:jnp.zeros((capacity,*x.shape[1:]),x.dtype),common)
        raw=old.store_rows(raw,common,jnp.int32(0))
        last=start_round
        for n in range(start_round+1,final_round+1):
            stamp=path(name,n,"commit")
            if not stamp.exists():
                break
            receipt=run.read(stamp)
            replay=path(name,n,"replay")
            old.verify_collection(replay,run.read(path(name,n,"collection")),run.pack_scenario(designs(n)),per_round)
            if receipt["student_transitions"]!=n*per_round or receipt["replay_sha256"]!=sha(replay):
                raise RuntimeError("Training ledger mismatch")
            raw=old.store_rows(raw,old.load_replay(replay,worlds,protocol.T),jnp.int32((n-1)*worlds))
            last=n
        state=initial[calibration_for(name)] if last==start_round else checked_state(
            path(name,last,"checkpoint"),run.read(path(name,last,"commit")),s["template"])
        check_counts(state,last*fm_updates+args.offline_updates,last*rl_updates)
        arms[name]=dict(raw=raw,round=last,state=state)
    announce("online_resumed",consistency_weight=beta,teacher_kl_weight=args.teacher_kl)
    histories=evaluation.teacher_histories(protocol,s["settings"],s["teacher_params"],args.dev_seed,args.eval_worlds)

    def evaluate(n):
        target=args.out/"evaluation"/f"{n*per_round:08d}"
        for name,a in arms.items():
            out=target/f"{name}.json"
            if out.exists():
                continue
            announce("evaluating",variant=name,evaluation_transitions=n*per_round)
            if n==start_round:
                state=initial[calibration_for(name)]
            elif n==a["round"]:
                state=a["state"]
            else:
                state=checked_state(path(name,n,"checkpoint"),run.read(path(name,n,"commit")),s["template"])
            modes=("native",) if n==start_round+1 else ("native","teacher_native")
            result=evaluation.evaluate_policy(s["rollout"],state["model"],state["learner"],
                s["teacher_params"],protocol,s["settings"],s["w"],s["b"],args.dev_seed,args.eval_worlds,modes=modes)
            belief={c:s["audit"](state["model"],h,args.dev_seed) for c,h in histories.items()}
            fresh=None
            if n*per_round in (5_040_000,args.student_transitions):
                fresh=evaluation.evaluate_policy(s["rollout"],state["model"],state["learner"],
                    s["teacher_params"],protocol,s["settings"],s["w"],s["b"],args.fresh_seed,args.eval_worlds,
                    modes=("native","teacher_native","raw_min","raw_project"),margin=.05)
            row=dict(student_transitions=n*per_round,primary_transitions=s["warm"]["env_transitions"]+n*per_round,
                     dev_seed=args.dev_seed,fresh_seed=args.fresh_seed,metrics=result,belief=belief,fresh=fresh)
            atomic(out,row)
            print("Evaluation",name,row["student_transitions"],
                  {mode:{c:{k:d["metrics"][k] for k in METRICS} for c,d in values.items()}
                   for mode,values in result.items()},flush=True)

    def evaluate_references():
        # Native pure-SCARED at the exact 15.04M data match, plus the FM-free
        # interval Teacher. Neither is used to choose training parameters.
        refpath=args.out/"reference_fresh.json"
        if not refpath.exists():
            announce("evaluating_frozen_references")
            stamp=run.read(args.pinned/"receipt.json")
            checkpoint=args.pinned/"learner.msgpack"
            if sha(checkpoint)!=stamp["source_sha256"] or stamp["seed"]!=seed or stamp["steps"]!=15_040_000:
                raise RuntimeError("Unexpected pinned SCARED comparison")
            loaded=restored(checkpoint)
            policy={k:loaded[k] for k in ("params","spectral","input_norm")}
            pure=make_scared_collector(protocol)
            refs={}
            for gain in (1.,.8,.6):
                refs[f"scared/{gain:.2f}"]={}
                for c in ("ID","OOD"):
                    design,rng=run.common_design(protocol,c,args.eval_worlds,args.fresh_seed)
                    events=pure(policy,*design,rng,jnp.float32(gain))
                    refs[f"scared/{gain:.2f}"][c]=run.all_analysis(protocol,events,design)
            state=initial["control"]
            refs["interval_teacher"]=evaluation.evaluate_policy(s["rollout"],state["model"],state["learner"],
                s["teacher_params"],protocol,s["settings"],s["w"],s["b"],args.fresh_seed,args.eval_worlds,
                modes=("interval_teacher",),margin=.05)["interval_teacher"]
            atomic(refpath,refs)
    for n in s["milestones"]:
        if n<=min(a["round"] for a in arms.values()):
            if n*per_round in (5_040_000,args.student_transitions):
                evaluate_references()
            evaluate(n)
    for n in range(min(a["round"] for a in arms.values())+1,final_round+1):
        for name,a in arms.items():
            if a["round"]>=n:
                continue
            start=perf_counter()
            design=designs(n)
            packed=run.pack_scenario(design)
            state=a["state"]
            announce("collecting",variant=name,round=n)
            replay,stamp=path(name,n,"replay"),path(name,n,"collection")
            if replay.exists():
                rows=old.load_replay(replay,worlds,protocol.T)
                receipt=run.read(stamp) if stamp.exists() else old.collection_receipt(replay,stamp,packed,rows,None)
                old.verify_collection(replay,receipt,packed,per_round)
            else:
                trace=s["collect"](state["model"],pilot.policy_for_rollout(state["learner"],True),
                                    *design,posterior.key(seed,old.TRAIN_STREAM+1,n-1),None,s["probe"],s["tau"])
                rows=pilot.record(protocol,trace,design,s["teacher_params"],s["settings"])
                replay.parent.mkdir(parents=True,exist_ok=True)
                run.save_npz(replay,rows)
                receipt=old.collection_receipt(replay,stamp,packed,rows,perf_counter()-start)
            raw=old.store_rows(a["raw"],rows,jnp.int32((n-1)*worlds))
            a["raw"]=raw
            count=jnp.int32(n*worlds)
            model,opt=state["model"],state["fm_optimizer"]
            fm_start=perf_counter()
            for i in range((n-1)*fm_updates,n*fm_updates):
                part=old.fm_batch(raw,count,posterior.key(seed,830,i))
                model,opt,fm_info=s["reg_step"](model,opt,part,s["predictor"],s["reward_stats"],
                    jnp.float32(0.),posterior.key(seed,831,i),
                    jnp.float32(beta if calibration_for(name)=="fm_consistency" else 0.))
            fm_metrics=finite(fm_info)
            fm_seconds=perf_counter()-fm_start
            encode_start=perf_counter()
            ids=jnp.stack([replay_indices(count,posterior.key(seed,840,i))
                           for i in range((n-1)*rl_updates,n*rl_updates)])
            contexts,groups=lazy_contexts(raw,model,n*worlds,ids,s["encode"],seed)
            contexts.block_until_ready()
            if n==start_round+1 and name==args.arms[0]:
                atomic(args.out/"lazy_parity.json",verify_lazy(raw,model,n*worlds,ids,contexts,s["encode"],seed))
            encode_seconds=perf_counter()-encode_start
            learner=state["learner"]
            rl_start=perf_counter()
            for k,i in enumerate(range((n-1)*rl_updates,n*rl_updates)):
                batch=batch_from_indices(raw,ids[k],contexts[k])
                learner,info=s["update_scared"](learner,batch,posterior.key(seed,841,i),jnp.float32(kl_for(name)))
            rl_metrics=finite(info)
            rl_seconds=perf_counter()-rl_start
            trained=dict(model=model,fm_optimizer=opt,learner=learner)
            check_counts(trained,n*fm_updates+args.offline_updates,n*rl_updates)
            checkpoint=path(name,n,"checkpoint")
            commit=save_state(checkpoint,trained,round=n,student_transitions=n*per_round,
                replay_sha256=receipt["replay_sha256"],scenario_sha256=receipt["scenario_sha256"],
                new_speed_cost=receipt["positive_speed_cost"],seconds=perf_counter()-start,
                fm_seconds=fm_seconds,replay_encode_seconds=encode_seconds,scared_seconds=rl_seconds,
                replay_groups_encoded=groups,fm_metrics=fm_metrics,scared_metrics=rl_metrics,
                new_online_presentations=(n-start_round)*(fm_updates*pilot.FM_BATCH+rl_updates*pilot.RL_BATCH)*protocol.T)
            atomic(path(name,n,"commit"),commit)
            write_jsonl(args.out/name/"metrics.jsonl",commit)
            # Only discard a superseded transient checkpoint owned by THIS
            # run. Keep every predeclared milestone and every replay.
            if n-1>start_round and n-1 not in s["milestones"]:
                path(name,n-1,"checkpoint").unlink(missing_ok=True)
            a.update(round=n,state=trained)
            announce("committed",variant=name,round=n,seconds=commit["seconds"],
                     teacher_kl=rl_metrics["teacher_kl"],consistency_nll=fm_metrics["consistency_nll"])
        if n in s["milestones"]:
            if n*per_round in (5_040_000,args.student_transitions):
                evaluate_references()
            evaluate(n)
    if any(a["round"]!=final_round for a in arms.values()):
        raise RuntimeError("Missing final transition budget")
    announce("complete")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","pilot","archive","out","decoder","pinned"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--phase",choices=("calibration","online","all"),default="all")
    p.add_argument("--start-student-transitions",type=int,default=1_000_000)
    p.add_argument("--student-transitions",type=int,default=10_000_000)
    p.add_argument("--offline-updates",type=int,default=1024)
    p.add_argument("--teacher-kl",type=float,default=.1)
    p.add_argument("--fm-attention",choices=("cudnn","xla_block"))
    p.add_argument("--arms",choices=ARMS,nargs="+",default=ARMS)
    p.add_argument("--eval-worlds",type=int,default=32)
    p.add_argument("--dev-seed",type=int,default=DEV_SEED)
    p.add_argument("--fresh-seed",type=int,default=FRESH_SEED)
    args=p.parse_args()
    if args.offline_updates<1 or args.teacher_kl<0 or args.eval_worlds<2 or args.dev_seed==args.fresh_seed:
        p.error("Invalid calibration/regularization/evaluation settings")
    if len(set(args.arms))!=len(args.arms):
        p.error("Duplicate factorial arm")
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s=make_study(args)
        if args.phase in ("calibration","all"):
            calibration(args,s)
        if args.phase in ("online","all"):
            online(args,s)


if __name__=="__main__":
    main()
