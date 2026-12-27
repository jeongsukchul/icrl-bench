"""E195 paired source and estimator comparisons on the original Alchemy worlds."""
import fcntl,json
import numpy as np
from parity_spec import *
from replay195 import verify
from results import curves

def references(anchors,add,per,fmt,main):
    from parity_finish import validate
    source=json.loads((out(177)/'check.json').read_text())['sha256']
    for m in methods(177):
        group=[]
        label='Fixed'+m if m in methods(195) else m
        for s in SEEDS:
            entry,arr=validate(177,m,s,anchors)
            group.append(arr)
            for sp in splits(177):
                file=raw(177,s,m,sp)
                assert digest(file)==source[file.name]
                per.append(f'|{sp}|{label}|{s}|'+fmt(curves(arr[sp]),main)+'|')
        for sp in splits(177):add(sp,label,[g[sp] for g in group])
    count=0;different=0;actions=0
    for s in SEEDS:
        verify(s)
        for sp in splits(195):
            with np.load(raw(177,s,'FMReplay',sp)) as old,np.load(raw(195,s,'FM',sp)) as new:
                different+=int(np.count_nonzero(old['reward']!=new['reward']))
                actions+=int(np.count_nonzero(old['action']!=new['action']))
                count+=old['reward'].size
    write(out(195)/'reproduction.json',episodes=count,changed_returns=different,changed_actions=actions)
    return different==0

def contrasts(compare,val,delta):
    for m in methods(195):
        compare(m+'−Fixed'+m,val(m)-val('Fixed'+m))
        if m!='Point':compare(m+'−Point',val(m)-val('Point'))
    fixed=np.mean([val('Fixed'+m) for m in methods(195)[1:]],0)-val('FixedPoint')
    compare('difference of distribution mean−Point before and after the history change',delta-fixed)
    compare('FM−previous FMReplay',val('FM')-val('FMReplay'))

def explain():
    path=out(195)/'reproduction.json'
    gate=json.loads(path.read_text())
    return ('The four models were trained from scratch, per seed, on the same 70,400 transitions of ASTEROID visitation history and the same action labels. '
            'At evaluation each acts on its own and updates the history. The DPT, ASTEROID, DPTAux, Fixed families and FMReplay of [E177](E177.md) are existing reference values on the same tasks. '
            'Fixed is a fixed random-action history. OOD is bottleneck3, and success is submitting at least one +15 stone during the episode. '
            f"In the FM reproduction verification, out of {gate['episodes']} episodes, Return mismatched {gate['changed_returns']} times and individual actions mismatched in {gate['changed_actions']} cases. "
            'Since the same evaluation tasks are reused, this cannot be interpreted as an independent replication.')

if __name__=='__main__':
    from parity_finish import watch
    with (ROOT/'logs/E195-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch([195])
