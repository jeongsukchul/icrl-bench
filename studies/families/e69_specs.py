"""P1 matched actor adaptation, same E49 estimators and E68 evaluation."""
from common import ROOT, REPO
from e49_specs import N, H, K, SEEDS, teacher, model
from e68_specs import KINDS, digest
from p0_design import perturbations

ES = 2026122469
PROTOCOL = REPO/'research/protocols/20261219_p1_distillation.md'
OUT = ROOT/'reports/E69'
ARMS = ('Frozen','Offline','Relation','OnPolicy','Both')
MODES = ('Base','Hold')


def folder(s,a):
    return ROOT/f'models/E69/s{s}/{a}'


def raw(s,a,arm,sp):
    return ROOT/f'raw/E69-{s}-{a}-{arm}-{sp}.npz'


def shifts(sp):
    return perturbations(ES + (sp=='OOD'),'Mix')
