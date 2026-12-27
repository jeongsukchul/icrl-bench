"""Assign three consecutive arms per seed across the three A6000 slots."""

from pathlib import Path

import yaml


def queues(cfg):
    order = list(cfg["arms"])
    first = ["history", "fm_sample", "fm_tilt"]
    order = [a for a in first if a in order] + [a for a in order if a not in first]
    result = [[], [], []]
    for start in range(0, len(order), 3):
        for i, seed in enumerate(cfg["seeds"]):
            for offset, arm in enumerate(order[start:start + 3]):
                result[(i + offset) % 3].append(f"{seed} {arm}")
    return result


if __name__ == "__main__":
    cfg = yaml.safe_load(Path("configs/studies/darkpoint/paired.yaml").read_text())
    Path("logs").mkdir(exist_ok=True)
    for i, jobs in enumerate(queues(cfg)):
        Path(f"logs/slot-{i}.queue").write_text("\n".join(jobs) + "\n")
