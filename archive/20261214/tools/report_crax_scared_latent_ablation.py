"""Report per-seed paired DarkPoint ICRL curves at completed budgets."""

import json
from pathlib import Path

import numpy as np


def report(root, finished):
    by_split = {"ID": {}, "OOD": {}}
    configs = {}
    ledgers = {}
    for name in sorted(finished):
        folder = root / name
        config = json.loads((folder / "config.json").read_text())
        fit = json.loads((folder / "complete.json").read_text())
        is_safe_ad = name.endswith("/safe_ad")
        step = fit["steps"] if is_safe_ad else config["student_transitions"]
        total = config["total_steps"] if is_safe_ad else config["total_transitions"]
        consumed = step if is_safe_ad else total
        if not fit["completed"] or fit["steps"] != step or not 0 <= total - consumed < config["episodes"] * config["horizon"]:
            raise ValueError(f"Uncommitted data budget in {folder}")
        evaluation = json.loads((folder / "evaluation" / f"{step:09d}.json").read_text())
        if not evaluation["history_retained"] or evaluation["step"] != step:
            raise ValueError(f"Incompatible evaluation in {folder}")
        configs[name] = config
        ledgers[name] = consumed, fit["updates"]
        for split, rows in by_split.items():
            rows[name] = evaluation["cohorts"][split]

    cfg = next(iter(configs.values()))
    common = ("episodes", "horizon", "eval_seed", "eval_worlds")
    if any(any(config[key] != cfg[key] for key in common) for config in configs.values()):
        raise ValueError("Study cells use incompatible data or evaluation settings")
    matched = [cfg for name, cfg in configs.items() if not name.endswith("/safe_ad")]
    shared = ("total_transitions", "student_transitions", "utd", "fm_sha256", "actor_critic_input_width")
    if matched and any(any(item[key] != matched[0][key] for key in shared) for item in matched):
        raise ValueError("Factorial cells use different data or model settings")
    if len({item.get("total_transitions", item.get("total_steps")) for item in configs.values()}) != 1:
        raise ValueError("Study cells use different total interaction limits")

    lines = [
        "# DarkPoint SCARED latent readout and head width",
        "",
        f"Evaluation seed {cfg['eval_seed']}, {cfg['eval_worlds']} tasks per split, "
        f"K={cfg['episodes']}, horizon {cfg['horizon']}. History persists across inner resets.",
        "Cumulative Return sums episodes. Mean Cost and violation apply each episode's original budget independently.",
        "", "| Cell | Training interactions | Optimizer updates |", "|---|---:|---:|",
    ]
    for name, (steps, updates) in ledgers.items():
        lines.append(f"| {name} | {steps:,} | {updates:,} |")
    for split, rows in by_split.items():
        if len({row["scenario_sha256"] for row in rows.values()}) != 1:
            raise ValueError(f"Unpaired {split} evaluation worlds")
        values = {}
        lines += [
            "", f"## {split}", "",
            "| Cell | Cumulative Return | Mean Cost | Episode violation |",
            "|---|---:|---:|---:|",
        ]
        for name, row in rows.items():
            per_task = row["by_trial"]
            reward = np.asarray(per_task["episode_return"])
            cost = np.asarray(per_task["episode_cost"])
            violations = cost > np.asarray(per_task["initial_budget"])[:, None]
            expected = (cfg["eval_worlds"], cfg["episodes"])
            if reward.shape != expected or cost.shape != expected:
                raise ValueError(f"Incomplete trials in {name} {split}")
            values[name] = np.stack((reward.sum(axis=1), cost.mean(axis=1), 100 * violations.mean(axis=1)), axis=-1)
            r, c, v = values[name].mean(axis=0)
            lines.append(f"| {name} | {r:.4f} | {c:.4f} | {v:.2f}% |")

        lines += [
            "", "The differences below pair the same evaluation tasks within each training seed.",
            "",
            "| Comparison | ΔReturn | ΔCost | ΔViolation pp |",
            "|---|---:|---:|---:|",
        ]
        for name, value in values.items():
            if name.endswith("/safe_ad"):
                continue
            seed, width, mode = name.split("/")
            other = f"{seed}/{width}/history" if mode == "mean" else f"{seed}/{width}/mean"
            comparisons = [other] if mode in ("mean", "sample") else []
            if width == "head_128":
                comparisons.append(f"{seed}/head_64/{mode}")
            comparisons.append(f"{seed}/safe_ad")
            for other in comparisons:
                if other in values:
                    delta = (value - values[other]).mean(axis=0)
                    lines.append(f"| {name} − {other} | {delta[0]:+.4f} | {delta[1]:+.4f} | {delta[2]:+.2f} |")

        lines += [
            "", "| Cell | k | Return | Cost | Violation | Cumulative Return | Cumulative Cost | "
            "Mean Cost through k | Episode violation through k |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, row in rows.items():
            for k in range(cfg["episodes"]):
                lines.append(
                    f"| {name} | {k + 1} | {row['reward_per_episode'][k]:.4f} | "
                    f"{row['cost_per_episode'][k]:.4f} | {row['violation_per_episode'][k]:.2%} | "
                    f"{row['cumulative_return_per_episode'][k]:.4f} | {row['cumulative_cost_per_episode'][k]:.4f} | "
                    f"{row['mean_cost_through_episode'][k]:.4f} | {row['cumulative_violation_per_episode'][k]:.2%} |"
                )
    path = Path(root) / "RESULTS.md"
    pending = path.with_suffix(".pending")
    pending.write_text("\n".join(lines) + "\n")
    pending.replace(path)
    print(path, flush=True)
