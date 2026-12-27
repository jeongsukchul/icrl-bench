"""Rebuild the original HiddenRoute training pipeline for one fresh model seed."""
import sys
import jax
from p0_spec import SEEDS, REPEAT, guard, modeldir, HEADS, digest, note, file
import control_run
import reward_fit
import prefix_run
import outcome_bank
import partial_run
from prefix_model import Agent
from prefix_world import Game
from partial_agent import Partial

def repeat(s):
    assert REPEAT and s in SEEDS and len(jax.devices())==1 and jax.default_backend()=='gpu'
    for i in (145,146,147):
        guard(i)
    g=Game(81,s)
    control_run.train(93,g)
    if not (modeldir(130,s)/'attempts.sha').exists():
        reward_fit.fit(81,s)
    outcome_bank.collect(130,s,allowed_seeds=SEEDS)
    jax.clear_caches()
    modeldir(137,s).mkdir(exist_ok=True,parents=True)
    g,bank=partial_run.prepare(137,s)
    for h in HEADS:
        if not (modeldir(137,s)/('Fit'+h+'.json')).exists():
            partial_run.train(137,g,Partial(h,g.d,False),bank)
    del bank
    jax.clear_caches()
    modeldir(81,s).mkdir(exist_ok=True,parents=True)
    data=jax.device_put(prefix_run.archive(g))
    for m in ('DPT','ASTEROID'):
        if not (modeldir(81,s)/(m+'Full.json')).exists():
            prefix_run.train(g,Agent(m,g.d,g.a,True,g.k*g.h),'Full',data,m,{})
            jax.clear_caches()
    del data
    note('trained',s)
    from p0_route import run
    from p0_probe import run as probe
    for i in (146,147):
        run(s,i)
        note('evaluated',i+3,s)
        jax.clear_caches()
    probe(s)
    note('completed',s)

if __name__=='__main__':
    repeat(int(sys.argv[1]))
