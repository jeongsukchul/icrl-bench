"""Validate matched DarkPoint studies without importing the simulator."""

from icrl_bench.inference.spec import LatentSpec
from icrl_bench.tasks import DARKPOINT

FIELDS = set(
    "total_steps utd head_width worlds round_steps replay_trials batch_size microbatch eval_every eval_worlds eval_seed particles nfe hold noise_seed".split()
)


def validate(cfg):
    matched = cfg.get("matched", False)
    if type(matched) is not bool:
        raise ValueError("matched must be boolean")
    if set(cfg) - {"matched"} != FIELDS | {"arms", "seeds"} or any(
        type(cfg[k]) is not int or cfg[k] <= 0 for k in FIELDS
    ):
        raise ValueError("Expected positive integer study fields from paired.yaml")
    if cfg["head_width"] not in (64, 128) or cfg["batch_size"] % cfg["microbatch"] or cfg["particles"] % 2:
        raise ValueError("Invalid head width, microbatch or antithetic particle count")
    seeds = cfg["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Use unique nonnegative training seeds")
    if not cfg["arms"]:
        raise ValueError("Empty study")
    for name, arm in cfg["arms"].items():
        if not name.isidentifier() or set(arm) - {
            "estimator",
            "readout",
            "temperature",
            "full_budget",
            "explicit",
        }:
            raise ValueError(f"Invalid arm {name}")
        explicit, full = arm.get("explicit", False), arm.get("full_budget", False)
        if type(explicit) is not bool or type(full) is not bool:
            raise ValueError(f"Invalid policy or budget flags for {name}")
        if arm.get("estimator") == "none":
            if explicit or arm.get("readout") != "zero" or "temperature" in arm or matched:
                raise ValueError("History is a separate control with zero readout")
            continue
        if full:
            raise ValueError("Only history can use the full Student budget")
        spec = LatentSpec.darkpoint(arm, cfg["particles"])
        if matched and (not explicit or spec.readout == "set"):
            raise ValueError("Matched arms require identical public + single-code policy inputs")


def preparation(source, study):
    t = study.complete(source / "teacher", "policy.msgpack")
    a = study.complete(source / "archive", "data.npz")
    f = study.complete(source / "models/fm", "model.msgpack")
    spec = study.read(source / "teacher/config.json")
    fit = study.read(source / "models/fm/config.json")
    if (spec["task"], spec["K"], spec["H"]) != (DARKPOINT.name, DARKPOINT.episodes, DARKPOINT.horizon):
        raise ValueError("Expected DarkPoint K20 H75")
    if not (
        t
        and a
        and f
        and t["sha256"] == a["teacher_sha256"] == f["teacher_sha256"]
        and a["sha256"] == f["archive_sha256"] == fit["archive_sha256"]
        and f["method"] == "fm"
        and fit["sample_cap"] == f["sampled_transitions"] == f["selected_sampled_transitions"]
    ):
        raise ValueError("Inconsistent frozen Teacher, archive or fixed-cap FM")
    split = study.read(source / "archive/split.json")
    expected = study.split_archive({"z": range(a["tasks"])}, fit["batch"], fit["seed"])
    if split != {k: v.tolist() for k, v in expected.items()}:
        raise ValueError("Archive split differs from supervised FM")
    return t, a, f, fit, expected
