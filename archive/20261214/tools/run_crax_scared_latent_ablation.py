"""Compare SCARED head widths and reads of a common frozen task posterior."""

import argparse
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import run_crax_fm_policy as fm
import run_crax_fm_scared_tilt as scared
import run_crax_multitask_posterior as study
from crax_native_point import configure_paper_model

import icrl_bench.pipelines.crax_posterior as posterior
from icrl_bench.artifacts import restored
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import learner
from icrl_bench.learners.scared import model as net
from icrl_bench.pipelines.paired_readout import make_sampler
from icrl_bench.tasks import DARKPOINT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Completed Teacher, archive, and supervised FM"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-input", choices=("history", "mean", "sample"), required=True)
    parser.add_argument("--head-width", choices=(64, 128), type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--total-steps", type=int, default=12_000_000)
    parser.add_argument("--utd", type=int, default=64)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--round-steps", type=int, default=65_536)
    parser.add_argument("--replay-trials", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=scared.BATCH)
    parser.add_argument("--microbatch", type=int, default=scared.MICROBATCH)
    parser.add_argument("--eval-every", type=int, default=1_000_000)
    parser.add_argument("--eval-worlds", type=int, default=32)
    parser.add_argument("--eval-seed", type=int, default=2026121001)
    parser.add_argument("--allow-cpu", action="store_true", help="Run small execution checks on CPU")
    args = parser.parse_args()

    if (
        min(
            args.utd,
            args.worlds,
            args.round_steps,
            args.replay_trials,
            args.batch_size,
            args.microbatch,
            args.eval_every,
            args.eval_worlds,
        )
        < 1
        or args.batch_size % args.microbatch
    ):
        parser.error("Use positive experiment sizes and a batch divisible by its microbatch")
    if not args.allow_cpu and (jax.default_backend() != "gpu" or len(jax.local_devices()) != 1):
        parser.error("Select one GPU with CUDA_VISIBLE_DEVICES")

    run(args)


def run(args, *, arm=None, models=None):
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
    if arm and arm.get("full_budget"):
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
    explicit = bool(arm and arm.get("explicit"))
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
    features = protocol.frame_size + protocol.evidence_size
    width = (protocol.public_size if explicit else net.WIDTH) + code_size
    base = learner.initial_state(
        posterior.key(args.seed, 2100), features, protocol.action,
        head_input_size=width if explicit else None, head_width=args.head_width,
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
        state = scared.initialize(protocol, teacher_settings, base, 0.0, args.seed, head_width=args.head_width)
    sampler = readout = None
    if arm is None:
        readout = None if args.latent_input == "history" else args.latent_input
        active = readout is not None
        particles, nfe, hold = 16, 16, 8
    else:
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
    collector = fm.make_collector(
        protocol,
        teacher_settings,
        None,
        particles=particles,
        nfe=nfe,
        hold=hold,
        temperature=None,
        student_actor=actor,
        explicit_actor=explicit,
        stored_size=stored,
        latent_readout=readout,
        latent_sampler=sampler,
    )
    record = dict(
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
        fm_sha256=fm_fit["sha256"],
        teacher_transitions=teacher_fit["steps"] + teacher_fit.get("validation_steps", 0),
        archive_transitions=archive_fit["steps"],
        fm_fit_presentations=fm_fit["sampled_transitions"],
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
        initialization="random public+belief heads" if explicit else "paired random SCARED with zero latent columns",
        fm="shared frozen supervised posterior, 16 fixed antithetic proposals, Euler16, refresh8",
    )
    if arm is not None:
        for key in ("fm", "fm_sha256", "fm_fit_presentations"):
            record.pop(key)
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
    )


if __name__ == "__main__":
    main()
