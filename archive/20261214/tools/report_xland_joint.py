"""Summarize joint PPO and matched reset controls, including paired trial bootstraps."""

import argparse
from pathlib import Path

from plot_xland_posterior import plot
from queue_xland_joint import JOBS
from report_xland_posterior import SEEDS, main

from icrl_bench.inference.spec import XLAND_MATCHED

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matched", action="store_true", help="Report only the four 16-candidate arms")
    cli.add_argument("--root", type=Path, default=Path("runs/xland_joint"))
    args = cli.parse_args()
    if args.matched:
        main(args.root, list(XLAND_MATCHED), SEEDS, joint=True, output=args.root / "matched")
    else:
        main(args.root, [arm for arm, s in JOBS if s == 42], SEEDS, joint=True)
        plot(args.root, joint=True)
