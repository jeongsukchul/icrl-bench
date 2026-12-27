"""E50 reuses E49 checkpoint paths, but all evaluation worlds and noises are new."""
from e49_specs import SEEDS, N, K, H, ROOT, REPO, model, teacher
from p0_design import perturbations

ES = 2026122450
RESETS = ('Mix', 'Fixed')
ARMS = {a: tuple(prefix + x for x in ('Base','Hold','Random','Z','Replay'))
        for a,prefix in [('fm','FM'), ('gaussian','Gaussian')]}
ARMS['rma'] = ('Point',)
OUT = ROOT/'reports/E50'
PROTOCOL = REPO/'research/protocols/20261219_success_reuse.md'

def raw(s,a,sp,reset):
    return ROOT/f'raw/E50-{s}-{a}-{sp}-{reset}.npz'

def shifts(sp,reset):
    return perturbations(ES + (sp=='OOD'),reset)
