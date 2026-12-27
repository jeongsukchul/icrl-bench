"""Plan, prepare or execute the paired DarkPoint posterior study."""

import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from icrl_bench.artifacts import sha
from icrl_bench.pipelines.darkpoint_study import FIELDS, preparation, validate
from icrl_bench.tasks import DARKPOINT

DEFAULT = Path(__file__).resolve().parents[1] / "configs/studies/darkpoint/paired.yaml"


def prepare(args, methods, study, data):
    from icrl_bench.context.native_latent_teacher import TaskSettings
    from icrl_bench.learners.scared.model import configure_paper_model
    from icrl_bench.pipelines.crax_posterior import Protocol

    t, a, _, fit, split = data
    configure_paper_model()
    settings = TaskSettings(**t["settings"])
    protocol = Protocol(DARKPOINT.name, DARKPOINT.episodes, DARKPOINT.horizon)
    opts = SimpleNamespace(
        seed=fit["seed"],
        adapter_batch=fit["batch"],
        adapter_epochs=fit["epochs"],
        attention=fit["attention"],
        learner_attention="xla_block256",
        encoder_remat="on",
        nfe=args.nfe,
    )
    with np.load(args.source / "archive/data.npz", allow_pickle=False) as items:
        archive = {name: items[name] for name in ("frames", "evidence", "valid", "z")}
    if len(archive["z"]) != a["tasks"] or int(archive["valid"].sum()) != a["steps"]:
        raise ValueError("Archive cardinality mismatch")
    for method in sorted(methods - {"none", "fm"}):
        study.fit_adapter(
            opts, protocol, settings, archive, split, method, args.output, a, sample_cap=fit["sample_cap"]
        )


def run_student(args, *, arm, models):
    """Build one Student from the shared frozen Teacher and selected posterior."""
    import jax
    import jax.numpy as jnp
    import run_crax_fm_policy as fm
    import run_crax_fm_scared_tilt as scared
    import run_crax_multitask_posterior as study

    import icrl_bench.pipelines.crax_posterior as posterior
    from icrl_bench.artifacts import restored
    from icrl_bench.context import native_latent_teacher as teacher
    from icrl_bench.learners.scared import device, learner
    from icrl_bench.learners.scared import model as net
    from icrl_bench.learners.scared.model import configure_paper_model
    from icrl_bench.pipelines.fm_collector import make_sampler

    execution = device.options(args, args.batch_size, args.microbatch)
    refresh = getattr(args, "fm_refresh", "dense")
    use_evidence = not getattr(args, "no_event_summary", False)
    source = args.source.resolve()
    teacher_fit = study.complete(source / "teacher", "policy.msgpack")
    archive_fit = study.complete(source / "archive", "data.npz")
    fm_folder = source / "models/fm"
    fm_fit = study.complete(fm_folder, "model.msgpack")
    if not all((teacher_fit, archive_fit, fm_fit)):
        raise ValueError("Complete the Teacher, archive and supervised FM fits first")
    if (
        archive_fit["teacher_sha256"] != teacher_fit["sha256"]
        or fm_fit["teacher_sha256"] != teacher_fit["sha256"]
        or fm_fit["archive_sha256"] != archive_fit["sha256"]
        or fm_fit["method"] != "fm"
    ):
        raise ValueError("The Teacher, archive and FM lineage differs")
    prep_steps = teacher_fit["steps"] + teacher_fit.get("validation_steps", 0) + archive_fit["steps"]
    if arm.get("full_budget"):
        prep_steps = 0
    args.steps = args.total_steps - prep_steps
    if args.steps < 1:
        raise ValueError("Total steps must cover the shared preparation and positive Student transitions")

    jax.config.update("jax_default_matmul_precision", "highest")
    configure_paper_model()
    protocol = posterior.Protocol(DARKPOINT.name, DARKPOINT.episodes, DARKPOINT.horizon)
    teacher_settings = teacher.TaskSettings(**teacher_fit["settings"])
    model = restored(fm_folder / "model.msgpack")
    code_size = teacher_settings.code_size
    if model["stats"]["z_mean"].shape != (code_size,) or teacher_settings.public_size != protocol.public_size:
        raise ValueError("The frozen posterior does not match this DarkPoint protocol")
    explicit = bool(arm.get("explicit"))
    use_set = explicit and arm["readout"] == "set"
    stored = code_size * args.particles if use_set else code_size
    settings = learner.Settings(
        protocol.action,
        protocol.K,
        reward_multiplier=10.0,
        cost_multiplier=0.1,
        unused_budget_fraction=1.0,
        attention=fm.ATTENTION,
        context_size=stored,
        public_size=protocol.public_size if explicit else 0,
        belief_size=code_size if explicit else 0,
        paper_optimizer=True,
        skip_inactive_cost_scorer=True,
        save_critic_matmuls=True,
    )
    features = protocol.frame_size + (protocol.evidence_size if use_evidence else 0)
    width = (protocol.public_size if explicit else net.WIDTH) + code_size
    base = learner.initial_state(
        posterior.key(args.seed, 2100),
        features,
        protocol.action,
        head_input_size=width if explicit else None,
        head_width=args.head_width,
    )
    actor = scared.actor
    if explicit:
        from icrl_bench.learners.scared import belief

        state = base
        if use_set:
            state["params"]["belief_pool"] = belief.SetEncoder(code_size).init(
                posterior.key(args.seed, 2103), jnp.zeros((1, stored))
            )
        state["optimizer"] = learner.PAPER_ADAM.init(state["params"])

        def actor(params, public, code):
            x = belief.features(params, public, code, code_size)
            return net.actor_distribution(params, "actor", x, primary=True)
    else:
        state = scared.initialize(
            protocol, teacher_settings, base, 0.0, args.seed, head_width=args.head_width, input_size=features
        )
    sampler = readout = None
    method = arm["estimator"]
    active = method != "none"
    particles, nfe, hold = args.particles, args.nfe, args.hold
    fit = fm_fit if method == "fm" else None
    if active and method != "fm":
        folder = models / method
        fit = study.complete(folder, "model.msgpack")
        if (
            not fit
            or fit["method"] != method
            or fit["teacher_sha256"] != teacher_fit["sha256"]
            or fit["archive_sha256"] != archive_fit["sha256"]
            or fit["selected_sampled_transitions"] != fm_fit["selected_sampled_transitions"]
        ):
            raise ValueError(f"Prepare a matched {method} adapter first")
        other = restored(folder / "model.msgpack")
        for k in ("z_mean", "z_std"):
            np.testing.assert_allclose(other["stats"][k], model["stats"][k], atol=1e-6)
        model = other
    if active:
        cost_fn = None
        if arm["readout"] == "tilt":
            reference = restored(source / "teacher/policy.msgpack")

            def cost_fn(public, codes):
                worlds = jnp.broadcast_to(public[:, None, :], (*codes.shape[:2], public.shape[-1]))
                return teacher.values_from_code(reference, worlds, codes, teacher_settings)[1]

        sampler = make_sampler(
            arm, particles=particles, nfe=nfe, noise_seed=args.noise_seed, dim=code_size, cost_fn=cost_fn
        )
    initial = {"fm": model, "fm_optimizer": None} if active else None
    collector_options = dict(
        use_evidence=use_evidence,
        particles=particles,
        nfe=nfe,
        hold=hold,
        temperature=None,
        student_actor=actor,
        explicit_actor=explicit,
        stored_size=stored,
        latent_readout=readout,
    )
    collector = fm.make_collector(protocol, teacher_settings, None, latent_sampler=sampler, **collector_options)
    training_collector = None
    if method == "fm" and arm["readout"] in ("sample", "mean") and refresh != "dense":
        single = arm["readout"] == "sample" and refresh == "single"
        # Sparse small GEMMs changed Sample rollout trajectories on the V100.
        # Keep that combination out of training, including when running every arm.
        compact = arm["readout"] == "mean" and refresh == "compact"
        if single or compact:
            training_sampler = make_sampler(
                arm, particles=particles, nfe=nfe, noise_seed=args.noise_seed, dim=code_size, select_first=single
            )
            training_collector = fm.make_collector(
                protocol, teacher_settings, None, latent_sampler=training_sampler,
                compact_refresh=compact, **collector_options
            )
    if refresh != "dense":
        # The same strategy is recorded across the entire paired study.
        execution["fm_refresh"] = refresh
    if not use_evidence:
        if explicit:
            raise ValueError("The explicit policy has no history encoder to ablate")
        execution["no_event_summary"] = True
    record = dict(
        **execution,
        task="darkpoint",
        seed=args.seed,
        latent_input=args.latent_input,
        head_width=args.head_width,
        transformer_width=net.WIDTH,
        transformer_layers=net.LAYERS,
        transformer_heads=net.HEADS,
        actor_critic_input_width=width,
        settings=asdict(settings),
        teacher_sha256=teacher_fit["sha256"],
        archive_sha256=archive_fit["sha256"],
        teacher_transitions=teacher_fit["steps"] + teacher_fit.get("validation_steps", 0),
        archive_transitions=archive_fit["steps"],
        student_transitions=args.steps,
        total_transitions=args.total_steps,
        utd=args.utd,
        worlds=args.worlds,
        round_steps=args.round_steps,
        replay_trials=args.replay_trials,
        batch=args.batch_size,
        microbatch=args.microbatch,
        eval_seed=args.eval_seed,
        eval_worlds=args.eval_worlds,
        eval_every=args.eval_every,
        episodes=protocol.K,
        horizon=protocol.H,
        device=jax.devices()[0].device_kind,
        initialization="random public+belief heads"
        if explicit
        else "paired random SCARED with zero latent columns",
    )
    if not prep_steps:
        record.update(teacher_transitions=0, archive_transitions=0)
    record.update(
        treatment=arm,
        adapter_sha256=fit["sha256"] if active else None,
        adapter_presentations=fit["selected_sampled_transitions"] if active else 0,
        particles=particles,
        nfe=nfe,
        hold=hold,
        noise_seed=args.noise_seed,
        history_retained=True,
        standardized=True,
        frozen_estimator=True,
    )
    study.config(args.output, record)
    args.arm = "policy"
    args.updates_per_round = 1
    (args.output / "replay").mkdir(exist_ok=True)
    scared.train(
        args,
        protocol,
        teacher_settings,
        None,
        settings,
        initial,
        state,
        collector,
        args.output,
        prep_steps,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        prune_replay=True,
        training_collector=training_collector,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["plan", "prepare", "train", "report"])
    cli.add_argument("--config", type=Path, default=DEFAULT)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--arm")
    cli.add_argument("--seed", type=int)
    cli.add_argument("--allow-cpu", action="store_true")
    from icrl_bench.learners.scared import device

    device.arguments(cli)
    cli.add_argument("--fm-refresh", choices=("dense", "single", "compact"), default="dense",
                     help="Train only. single preselects FM Sample, compact buckets FM Mean. Other arms stay dense.")
    cli.add_argument("--no-event-summary", action="store_true",
                     help="Omit public event summaries from the policy history. The frozen estimator is unchanged.")
    args = cli.parse_args()
    if args.stage == "report":
        from icrl_bench.pipelines.darkpoint_study import report

        print(report(args.output))
        return
    if args.source is None:
        cli.error("--source is required for plan, prepare and train")
    cfg = yaml.safe_load(args.config.read_text())
    validate(cfg)
    if args.arm and args.arm not in cfg["arms"] or args.seed is not None and args.seed not in cfg["seeds"]:
        cli.error("Select an arm and seed declared in the study")
    for k in FIELDS:
        setattr(args, k, cfg[k])
    import jax
    import run_crax_multitask_posterior as study

    t, a, f, fit, split = data = preparation(args.source, study)
    prep = t["steps"] + t.get("validation_steps", 0) + a["steps"]
    arms = {k: v for k, v in cfg["arms"].items() if not args.arm or args.arm == k}
    seeds = cfg["seeds"] if args.seed is None else [args.seed]
    if args.total_steps <= prep:
        cli.error("Budget must exceed preparation cost")
    if args.stage == "plan":
        for name, arm in arms.items():
            cost = 0 if arm.get("full_budget") else prep
            print(name, arm, "seeds", seeds, "preparation", cost, "student", args.total_steps - cost)
        return
    if not args.allow_cpu and (jax.default_backend() != "gpu" or len(jax.local_devices()) != 1):
        cli.error("Select one GPU with CUDA_VISIBLE_DEVICES")
    jax.config.update("jax_default_matmul_precision", "highest")
    root = args.output.resolve()
    if root == args.source.resolve() or args.source.resolve() in root.parents:
        cli.error("Use a separate output directory")
    study.config(
        root,
        dict(
            study=cfg,
            teacher=t["sha256"],
            archive=a["sha256"],
            fm=f["sha256"],
            split=sha(args.source / "archive/split.json"),
        ),
    )
    if args.stage == "prepare":
        prepare(args, {arm["estimator"] for arm in arms.values()}, study, data)
        return
    for method in {arm["estimator"] for arm in arms.values()} - {"none", "fm"}:
        if not study.complete(root / "models" / method, "model.msgpack"):
            cli.error(f"Run prepare first. Missing {method}")

    for seed in seeds:
        for name, arm in arms.items():
            opts = SimpleNamespace(**vars(args))
            opts.output = root / f"seed_{seed}" / name
            opts.seed, opts.latent_input = seed, name
            run_student(opts, arm=arm, models=root / "models")


if __name__ == "__main__":
    main()
