"""Publish complete per-arm training curves and paired split evaluations locally."""
import time
from e69_report import GROUPS, folder, raw, job, SPLITS, MODES
from e40_stream import main

todo = [(s,a,arm,mode) for s,a,arm in GROUPS for mode in (*MODES,None)
        if mode is not None or arm!='Frozen']
while todo:
    ready = []
    for entry in todo:
        s,a,arm,mode = entry
        if (folder(s,a)/(arm+'.json')).exists() and (
            mode is None or all(raw(s,a,arm,sp).exists() for sp in SPLITS)):
            ready.append(entry)
    if ready:
        main(lambda:(job(*x) for x in ready))
        for x in ready:
            todo.remove(x)
    if todo:
        time.sleep(10)
