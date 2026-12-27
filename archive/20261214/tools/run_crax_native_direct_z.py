"""Frozen-Teacher history regression versus direct-z conditional FM.

Training labels are the original Teacher's actual E(c). Selection uses a
task-held-out offline energy score. Closed-loop native trials are independent
of fitting; the complete 20-episode history remains available between resets.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from flax.serialization import to_bytes
import jax
import jax.numpy as jnp
import numpy as np

from crax_native_point import NativeDarkPoint, configure_paper_model, exchange
from crax_scared_tasks import scenario_fingerprint
from run_crax_native_latent_teacher import score, key
from icrl_bench.context.estimators import native_direct_z as adapter
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha

K, H = adapter.EPISODES, adapter.HORIZON
T = K * H


def load_teacher(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    digest = sha(folder / "policy.msgpack")
    if digest != manifest["policy_sha256"]:
        raise RuntimeError("Frozen Teacher hash mismatch")
    settings = teacher.Settings(**json.loads((folder / "config.json").read_text())["learning"]["settings"])
    if settings.context_mode != "latent":
        raise ValueError("A learned, shared Teacher context encoder is required")
    return restored(folder / "policy.msgpack"), settings, digest


def read_archive(folders, teacher_params, settings, evidence=False):
    fields = {k: [] for k in ("x", "valid", "context", "episode", "seen", "seed", "budget")}
    receipt = []
    for folder in folders:
        for path in sorted(folder.glob("belief-data-*.npz")):
            with np.load(path, allow_pickle=False) as data:
                token, valid, budget = data["token"], data["valid"], data["budgets"]
                x, ep, seen = adapter.archive_frames(token, valid, budget, evidence=evidence)
                if valid.shape[1] != T:
                    raise ValueError("Expected full K20/H75 archives")
                for name, value in zip(fields, (x, valid, data["task_context"], ep, seen,
                                                 data["native_seeds"], budget), strict=True):
                    fields[name].append(value)
                receipt.append(dict(path=str(path), sha256=sha(path),
                                    tasks=len(valid), transitions=int(valid.sum())))
    if not receipt:
        raise ValueError("No c-labeled belief archive")
    data = {k: np.concatenate(v) for k, v in fields.items()}
    if len(np.unique(data["seed"])) != len(data["seed"]):
        raise ValueError("Split must group repeated task seeds; this pilot requires unique seeds")
    data["z"] = np.asarray(jax.jit(lambda c: teacher.encode_context(teacher_params, c, settings))(data["context"]))
    if data["context"].shape != (len(data["x"]), teacher.CONTEXT_SIZE) or not np.isfinite(data["z"]).all() or np.max(np.abs(data["z"])) > 1.000001:
        raise ValueError("Invalid original Teacher code targets")
    if len(np.unique(data["context"],axis=0)) != len(data["context"]):
        raise ValueError("Repeated actual task context requires grouped map-level split")
    return data, receipt


def split_tasks(data, batch, split_seed, fixed_split=None):
    if fixed_split is not None:
        lookup = {int(s):i for i,s in enumerate(data["seed"])}
        result = {k:np.asarray([lookup[int(s)] for s in fixed_split[k]],np.int64)
                  for k in ("train","validation","test")}
        assigned = np.concatenate(list(result.values()))
        if len(np.unique(assigned)) != len(assigned):
            raise ValueError("Fixed task split overlaps")
        extra = np.setdiff1d(np.arange(len(data["seed"])),assigned)
        result["train"] = np.concatenate((result["train"],extra))
        if len(result["train"])%batch:
            raise ValueError("Fixed split plus new training tasks must be divisible by batch")
        return result
    ids = np.random.default_rng(split_seed).permutation(len(data["seed"]))
    n = int(len(ids)*.8)//batch*batch
    m = (len(ids)-n)//2
    if min(n,m,len(ids)-n-m) < 1:
        raise ValueError("Not enough whole tasks for an independent split")
    return dict(train=ids[:n], validation=ids[n:n+m], test=ids[n+m:])


def diagnostic(model, method, teacher_params, settings, data, ids, batch, args, stream):
    fn = adapter.make_diagnostic(method, args.nfe, args.diagnostic_particles, settings, args.attention)
    samples = 24
    values = {}
    tags = {"seen": [], "late": []}
    for start in range(0, len(ids), batch):
        index = ids[start:start+batch]
        actual = len(index)
        index = np.pad(index, (0, batch-actual), mode="edge")
        steps = data["valid"][index].sum(1)
        t = np.floor(np.linspace(0, 1, samples)[None, :] * (steps-1)[:, None]).astype(np.int32)
        shape = (batch, samples, args.diagnostic_particles, settings.code_size)
        rng = key(args.seed, stream, start)
        if method == "prior":
            chosen = jax.random.randint(rng, shape[:-1], 0, len(model["prior"]))
            noise = (model["prior"][chosen] - model["stats"]["z_mean"]) / model["stats"]["z_std"]
        else:
            noise = jax.random.normal(rng, shape)
        out = jax.device_get(fn(model, teacher_params, data["x"][index], t, data["z"][index], noise))
        for name, array in out.items():
            values.setdefault(name, []).append(array[:actual])
        tags["seen"].append(data["seen"][index[:, None], t][:actual])
        tags["late"].append((data["episode"][index[:, None], t] >= 10)[:actual])
    values = {n: np.concatenate(v) for n, v in values.items()}
    tags = {n: np.concatenate(v) for n, v in tags.items()}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise RuntimeError("Nonfinite posterior diagnostic")
    # Equal whole-task weight, then equal sampled prefix weight.
    def aggregate(mask):
        n = mask.sum(1)
        return {k: float(((v*mask).sum(1)/np.maximum(n,1))[n>0].mean())
                for k,v in values.items()} if (n>0).any() else {}
    metrics = aggregate(np.ones_like(tags["seen"]))
    return dict(**metrics, tasks=len(ids), prefixes_per_task=samples,
                particles=args.diagnostic_particles, seen_prefix_fraction=float(tags["seen"].mean()),
                after_goal=aggregate(tags["seen"]), before_goal=aggregate(~tags["seen"]),
                late=aggregate(tags["late"]))


def fit(args, teacher_params, settings, digest):
    folder = args.run_dir
    final = folder / "fit.json"
    if final.exists():
        old = json.loads(final.read_text())
        if old["teacher_sha256"] != digest or sha(folder/"adapter.msgpack") != old["adapter_sha256"]:
            raise RuntimeError("Changed completed adapter")
        return
    start = perf_counter()
    data, receipt = read_archive(args.archive, teacher_params, settings, args.evidence)
    fixed_split = json.loads(args.fixed_split.read_text())["split"] if args.fixed_split else None
    split = split_tasks(data, args.batch, args.split_seed, fixed_split)
    stats = adapter.fit_statistics(data["x"], data["valid"], data["z"], split["train"])
    config = dict(method=args.method, teacher_sha256=digest, teacher_encoder="original frozen E(c)",
                  seed=args.seed, split_seed=args.split_seed, epochs=args.epochs,
                  batch=args.batch, lr=args.lr, nfe=args.nfe, attention=args.attention,
                  tasks=len(data["seed"]), transitions=int(data["valid"].sum()), evidence_memory=args.evidence,
                  history=dict(frame_size=adapter.FRAME_SIZE, evidence_size=adapter.EVIDENCE_SIZE*int(args.evidence), width=net.WIDTH, layers=net.LAYERS,
                               heads=net.HEADS, max_steps=T, causal=True, across_episodes=True),
                  normalization="train-only stats; same original z units restored and clipped to [-1,1]",
                  selection="minimum validation population energy U-score; validation seeds not used in gradients",
                  split={k: data["seed"][v].tolist() for k,v in split.items()},
                  split_transitions={k: int(data["valid"][v].sum()) for k,v in split.items()},
                  dataset=receipt,
                  code_sha256=sha(Path(adapter.__file__)), runner_sha256=sha(Path(__file__)))
    if args.method=="gaussian":
        config.update(posterior_family="diagonal_gaussian",std_floor_standardized=adapter.GAUSSIAN_STD_FLOOR,
                      objective="conditional Gaussian negative log likelihood of standardized frozen z")
    if (folder/"config.json").exists() and json.loads((folder/"config.json").read_text()) != config:
        raise RuntimeError("Use a new run directory for changed settings/data")
    atomic(folder/"config.json", config)
    p,spectral = adapter.initialize(key(args.seed,1), settings.code_size, args.method, args.evidence)
    opt = adapter.optimizer(args.lr)
    opt_state = opt.init(p)
    target = (data["z"]-np.asarray(stats["z_mean"]))/np.asarray(stats["z_std"])
    prior = jnp.asarray(data["z"][split["train"]])
    update = adapter.make_update(args.method, opt, args.attention)
    best = float("inf")
    best_epoch = 0
    train_log = []
    # Full checkpoint selection at deterministic supervised epoch boundaries.
    if (folder/"progress.json").exists():
        from flax.serialization import from_bytes
        progress = json.loads((folder/"progress.json").read_text())
        cp = folder/progress["checkpoint"]
        if sha(cp) != progress["sha256"]:
            raise RuntimeError("Corrupt fitting checkpoint")
        state = from_bytes(dict(params=p, opt=opt_state, spectral=spectral), cp.read_bytes())
        p, opt_state, spectral = state["params"], state["opt"], state["spectral"]
        best,best_epoch,train_log = progress["best"],progress["best_epoch"],progress["epochs"]
    for epoch in range(len(train_log)+1,args.epochs+1):
        tic = perf_counter()
        order = np.random.default_rng([args.seed,epoch]).permutation(split["train"])
        loss, norms = [], []
        for start_i in range(0,len(order),args.batch):
            idx = order[start_i:start_i+args.batch]
            p,opt_state,spectral,v,g = update(p,opt_state,spectral,stats["norm"],
                data["x"][idx],data["valid"][idx],target[idx],key(args.seed,100+epoch,start_i))
            loss.append(float(v)); norms.append(float(g))
            if not np.isfinite(loss[-1]+norms[-1]):
                raise RuntimeError(f"Nonfinite supervised update at epoch{epoch}, task{start_i}")
            if epoch == 1 and start_i % (args.batch*20) == 0:
                log(folder,dict(stage="learning",method=args.method,epoch=epoch,
                                trained_tasks=start_i+args.batch,loss=loss[-1],seconds=perf_counter()-tic))
        model = dict(params=p,spectral=spectral,stats=stats,prior=prior)
        val = diagnostic(model,args.method,teacher_params,settings,data,split["validation"],args.batch,args,10)
        row = dict(epoch=epoch,loss=float(np.mean(loss)),gradient_norm=float(np.mean(norms)),
                   validation=val,seconds=perf_counter()-tic)
        if val["energy"] < best:
            best,best_epoch = val["energy"],epoch
            durable_bytes(folder/"adapter.msgpack",to_bytes(model))
        train_log.append(row)
        checkpoint = folder/f"epoch-{epoch:03}.msgpack"
        durable_bytes(checkpoint,to_bytes(dict(params=p,opt=opt_state,spectral=spectral)))
        atomic(folder/"progress.json",dict(checkpoint=checkpoint.name,sha256=sha(checkpoint),
                                          best=best,best_epoch=best_epoch,epochs=train_log))
        # Retain previous committed state until after atomic pointer update.
        for path in folder.glob("epoch-*.msgpack"):
            if path != checkpoint:
                path.unlink()
        log(folder,dict(stage="epoch_complete",method=args.method,best_epoch=best_epoch,**row))
    model = restored(folder/"adapter.msgpack")
    report = {m:diagnostic(model,m,teacher_params,settings,data,split["test"],args.batch,args,11)
              for m in (args.method,"mean","prior")}
    atomic(final,dict(completed=True,method=args.method,teacher_sha256=digest,adapter_sha256=sha(folder/"adapter.msgpack"),
                       best_epoch=best_epoch,validation_energy=best,offline_test=report,
                       fitted_tasks=len(split["train"]),heldout_tasks=len(split["test"]),
                       new_simulator_steps=0,archive_transitions=int(data["valid"].sum()),
                       optimizer_updates=args.epochs*len(split["train"])//args.batch, evidence_memory=args.evidence,
                       supervised_token_presentations=args.epochs*int(data["valid"][split["train"]].sum()),
                       learning_seconds=sum(x["seconds"] for x in train_log),session_seconds=perf_counter()-start,
                       device=jax.devices()[0].device_kind))
    log(folder,dict(stage="fit_complete",method=args.method,best_epoch=best_epoch,offline_test=report))


class Collector:
    def __init__(self, method, nfe, settings, refresh, stochastic, evidence=False, adapted_actor=False, extra_memory_factory=None):
        self.task = NativeDarkPoint(K,H)
        self.method,self.settings,self.refresh,self.stochastic = method,settings,refresh,stochastic
        self.evidence = evidence
        if refresh=="search8" and not evidence:
            raise ValueError("search8 requires public event memory")
        self.adapted_actor = adapted_actor
        self.extra_memory_factory = extra_memory_factory
        self.act = adapter.make_actor(method,nfe,settings,stochastic=stochastic) if method in ("nominal","fm","gaussian") else None
        if adapted_actor:
            if not evidence or method not in ("nominal","fm"):
                raise ValueError("Posterior PPO requires an event-memory adapter")
            from icrl_bench.learners.ppo import native_posterior_ppo as learner
            self.act = learner.make_actor(method,nfe,settings,stochastic)
        @jax.jit
        def fixed_action(params, p, z, rng):
            mean,ls = teacher.action_from_code(params,p,z,settings)
            return jnp.tanh(mean+jnp.exp(ls)*jax.random.normal(rng,mean.shape) if stochastic else mean)
        self.fixed_action = fixed_action
        self.encode = jax.jit(lambda params,c:teacher.encode_context(params,c,settings))

    def collect(self, model, params, scenarios, noise_key, *, record=False, training=False):
        layouts,budgets,seeds = scenarios
        worlds = len(budgets)
        lanes_all = np.arange(worlds)
        workers = self.task.pool(worlds)
        init = exchange(workers,lanes_all,"reset",[(float(x[0]),H,K,int(s),float(b),False)
                            for x,b,s in zip(layouts,budgets,seeds,strict=True)])
        obs = np.asarray([row[0] for row in init],np.float32)
        realized = np.asarray([row[1] for row in init],np.float64)
        remaining = budgets.copy()
        episode,age = np.zeros(worlds,np.int32),np.zeros(worlds,np.int32)
        previous = np.zeros((worlds,5),np.float32)
        memory = adapter.EventMemory(worlds) if self.evidence else None
        extra_memory = self.extra_memory_factory(worlds) if self.extra_memory_factory else None
        cache = net.init_cache(worlds,T) if self.act else None
        z = jnp.zeros((worlds,self.settings.code_size),jnp.float32)
        r,c,l = np.zeros((worlds,K)),np.zeros((worlds,K)),np.zeros((worlds,K),np.int32)
        clipped_total = 0.
        token = np.zeros((worlds,T,52),np.float32) if record else None
        valid = np.zeros((worlds,T),bool) if record else None
        context = None
        rollout = None
        if training:
            if not self.adapted_actor:
                raise ValueError("Constrained fine-tuning requires adapted actor")
            from icrl_bench.learners.ppo.native_posterior_ppo import PUBLIC_SIZE
            zeros = lambda *shape: np.zeros((T,worlds,*shape),np.float32)
            rollout = teacher.Rollout(zeros(PUBLIC_SIZE),zeros(self.settings.code_size),
                zeros(2),zeros(),zeros(2),zeros(2),zeros(),zeros(),zeros(),zeros(),
                np.zeros((T,worlds),bool),np.zeros((T,worlds),bool))
        # Privileged queries happen only for the oracle arm or when recording
        # supervised **training** labels. Blind action function has no c input.
        if self.method == "oracle" or record:
            context = np.asarray([row[1] for row in exchange(workers,lanes_all,"belief_state",[None]*worlds)],np.float32)
        if self.method == "oracle":
            z = self.encode(params,context)
        elif self.method == "mean":
            z = jnp.broadcast_to(model["stats"]["z_mean"],z.shape)
        for t in range(T):
            active = episode<K
            lanes = np.flatnonzero(active)
            if not len(lanes):
                break
            x = adapter.frame(obs,remaining,budgets,age,episode,previous)
            if memory is not None:
                x = memory.append(x,active)
            if extra_memory is not None:
                x = extra_memory.append(x,active)
            # Independent sampler and actor RNG streams. Using the same seed
            # across methods preserves the common lane/step actor random
            # numbers; different termination times are not forcibly aligned.
            sk = jax.random.fold_in(jax.random.fold_in(noise_key,1),t)
            ak = jax.random.fold_in(jax.random.fold_in(noise_key,2),t)
            if self.act:
                refresh = (active if self.refresh in ("step","episode_noise") else
                           active & (age==0) if self.refresh=="episode" else
                           active & ((x[:,32]>0.) | (age%8==0)) if self.refresh=="search8" else active & (t==0))
                if self.refresh=="episode_noise":
                    base = jax.random.fold_in(noise_key,1)
                    sk = jax.vmap(lambda i,e:jax.random.fold_in(jax.random.fold_in(base,i),e))(
                        jnp.arange(worlds),jnp.asarray(episode))
                out = self.act(model,params,x,z,cache,np.int32(t),sk,ak,refresh)
                if self.adapted_actor:
                    a,raw,lp,mean,ls,vr,vc,p,z,clip,cache = out
                    if training:
                        raw,lp,mean,ls,vr,vc,p,used_z = map(np.asarray,(raw,lp,mean,ls,vr,vc,p,z))
                else:
                    a,z,clip,cache = out
                clipped_total += float(np.asarray(clip)[refresh].sum())
            elif self.method == "prior":
                idx = jax.random.randint(sk,(worlds,),0,len(model["prior"]))
                z = jnp.where(jnp.asarray((age==0)&active)[:,None],model["prior"][idx],z)
                a = self.fixed_action(params,x[:,:teacher.PUBLIC_SIZE],z,ak)
            else:
                a = self.fixed_action(params,x[:,:teacher.PUBLIC_SIZE],z,ak)
            a = np.asarray(a)
            if not np.isfinite(a[lanes]).all():
                raise RuntimeError("Nonfinite closed-loop adapter actions")
            wave = exchange(workers,lanes,"step",[(a[i].tolist(),False) for i in lanes])
            for i,(outcome,label) in zip(lanes,wave,strict=True):
                post,b,rew,cost,ended,outer = outcome
                if label is not None:
                    raise RuntimeError("No expert action labels in blind rollout")
                ep = episode[i]
                r[i,ep] += rew; c[i,ep] += cost; l[i,ep] += 1
                expected = budgets[i] if ended else budgets[i]-c[i,ep]
                if not np.isclose(b,expected,atol=2e-5,rtol=1e-6):
                    raise RuntimeError("Budget/cost accounting changed")
                if not np.isfinite(np.asarray(post)).all() or not np.isfinite(rew+cost+b):
                    raise RuntimeError("Nonfinite simulator transition")
                if training:
                    # One crossing event per inner episode, so cumulative
                    # trial cost is exactly the number of violated budgets.
                    risk = float(remaining[i]>=0. and float(remaining[i])-cost<0.)
                    for field,value in zip(rollout,(p[i],used_z[i],raw[i],lp[i],mean[i],ls[i],
                                        vr[i],vc[i],rew,risk,True,outer),strict=True):
                        field[t,i] = value
                if record:
                    token[i,t] = np.concatenate((obs[i],[remaining[i]],a[i],[rew,cost],post,[ended]))
                    valid[i,t] = True
                obs[i],remaining[i],previous[i] = post,b,(*a[i],rew,cost,ended)
                age[i] = 0 if ended else age[i]+1
                episode[i] += int(ended)
                if outer != (episode[i]==K):
                    raise RuntimeError("Native trial boundary mismatch")
        if not np.all(episode==K):
            raise RuntimeError("Incomplete closed-loop trial")
        archive = dict(token=token,valid=valid,budgets=budgets,native_seeds=seeds,task_context=context) if record else None
        base = (r,c,l,realized,clipped_total,archive)
        if training:
            np.testing.assert_array_equal(rollout.cost.sum(0),(c>budgets[:,None]).sum(1))
            if int(rollout.valid.sum()) != int(l.sum()) or not np.all(rollout.ended.sum(0)==1):
                raise RuntimeError("Incomplete outer-task PPO buffer")
            return (*base,rollout)
        return base

    def close(self):
        self.task.close()


def evaluate(args, params, settings, teacher_sha):
    folder = args.run_dir
    artifact = args.model_dir or folder
    fit = json.loads((artifact/"fit.json").read_text())
    if fit["teacher_sha256"]!=teacher_sha or sha(artifact/"adapter.msgpack")!=fit["adapter_sha256"]:
        raise RuntimeError("Adapter/Teacher provenance mismatch")
    method = args.method
    if method in ("nominal","fm","gaussian") and fit["method"]!=method:
        raise ValueError("Wrong adapter checkpoint method")
    model = restored(artifact/"adapter.msgpack")
    evidence = fit.get("evidence_memory",False)
    collector = Collector(method,args.nfe,settings,args.refresh,not args.deterministic,evidence)
    try:
        for cohort in args.eval_cohorts:
            path = folder/f"{cohort.lower()}_results.json"
            protocol = dict(method=method,teacher_sha256=teacher_sha,adapter_sha256=fit["adapter_sha256"],
                            seed=args.eval_seed,cohort=cohort,worlds=args.eval_worlds,batch=args.eval_batch,
                            episodes=K,horizon=H,nfe=args.nfe,refresh=args.refresh,stochastic=not args.deterministic,
                            public_reset="released",privileged=(method=="oracle"),guard=False,student_q=False,evidence_memory=evidence)
            if path.exists():
                if json.loads(path.read_text())["evaluation_protocol"]!=protocol:
                    raise RuntimeError("Evaluation settings differ from committed result")
                continue
            begin = perf_counter()
            a,b,s = collector.task.evaluation_scenarios(args.eval_seed,args.eval_worlds,cohort)
            rows = []
            stream = 101 if cohort=="ID" else 102
            for start in range(0,len(b),args.eval_batch):
                sl = slice(start,start+args.eval_batch)
                result = collector.collect(model,params,(a[sl],b[sl],s[sl]),key(args.eval_seed,stream,start))
                rows.append(result[:5])
                log(folder,dict(stage="evaluating",method=method,cohort=cohort,
                                completed=min(start+args.eval_batch,len(b)),worlds=len(b),
                                partial_safe_success=float(np.mean(np.concatenate([r[0]>0 for r in rows])&
                                      (np.concatenate([r[1] for r in rows])<=b[:min(start+args.eval_batch,len(b)),None]))),
                                seconds=perf_counter()-begin))
            reward,cost,length,scene = (np.concatenate(v) for v in zip(*(r[:4] for r in rows),strict=True))
            result = score(reward,cost,length,b)
            result.update(evaluation_protocol=protocol,scenario_sha256=scenario_fingerprint(scene,b,s),
                          native_seeds=s.tolist(),seconds=perf_counter()-begin,
                          coordinate_clip_fraction=sum(r[4] for r in rows)/max(1,int(length.sum()) if args.refresh in ("step","episode_noise","search8") else reward.size if args.refresh=="episode" else args.eval_worlds),
                          first_goal_episode=[int(np.argmax(row>0)+1) if (row>0).any() else None for row in reward])
            atomic(path,result)
            log(folder,dict(stage="evaluation_complete",cohort=cohort,method=method,
                            **{k:result[k] for k in ("trial_return","cost","violation","safe_success_rate","seconds")}))
    finally:
        collector.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--archive",type=Path,nargs="+")
    p.add_argument("--mode",choices=("fit","eval","both"),default="both")
    p.add_argument("--method",choices=("nominal","fm","gaussian","mean","prior","oracle"),required=True)
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--split-seed",type=int,default=20265003)
    p.add_argument("--fixed-split",type=Path,help="Keep original held-out maps; add only new tasks to training")
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--nfe",type=int,default=16)
    p.add_argument("--diagnostic-particles",type=int,default=8)
    p.add_argument("--attention",choices=("xla","cudnn"),default="xla")
    p.add_argument("--eval-worlds",type=int,default=32)
    p.add_argument("--eval-batch",type=int,default=32)
    p.add_argument("--eval-seed",type=int,default=20265010)
    p.add_argument("--eval-cohorts",choices=("ID","OOD"),nargs="+",default=["ID"])
    p.add_argument("--refresh",choices=("step","episode","episode_noise","trial","search8"),default="step")
    p.add_argument("--deterministic",action="store_true")
    p.add_argument("--evidence",action="store_true",help="Causal public reward/cost event memory to posterior head")
    args = p.parse_args()
    if args.mode!="eval" and (args.method not in ("nominal","fm","gaussian") or not args.archive):
        p.error("Nominal/FM/Gaussian are fit with a labeled archive")
    if min(args.batch,args.epochs,args.nfe,args.diagnostic_particles,args.eval_worlds,args.eval_batch)<1:
        p.error("Positive counts required")
    args.run_dir.mkdir(parents=True,exist_ok=True)
    jax.config.update("jax_default_matmul_precision","highest")
    configure_paper_model()
    params,settings,digest = load_teacher(args.teacher)
    if args.mode in ("fit","both"):
        fit(args,params,settings,digest)
    if args.mode in ("eval","both"):
        evaluate(args,params,settings,digest)


if __name__=="__main__":
    main()
