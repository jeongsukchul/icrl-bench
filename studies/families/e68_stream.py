"""Validate both splits first. Never send intermediate rollouts."""
import time
from e68_report import SEEDS,KINDS,ACTORS,product,SPLITS,raw,eval_jobs
from e40_stream import main

todo = list(product(SEEDS,KINDS,ACTORS))
while todo:
    for s,a,kind in todo.copy():
        if all(raw(s,a,kind,sp).exists() for sp in SPLITS):
            main(lambda:eval_jobs(s,a,kind))
            todo.remove((s,a,kind))
    if todo:
        time.sleep(10)
