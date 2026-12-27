from common import ROOT, REPO

SEEDS = (42, 43, 44)
ES, N, K, H = 2026122449, 256, 20, 75
ARMS = {'fm': ('FM','FMHit','FMZero','FMExp','FMHold'),
        'gaussian': ('Gaussian','GaussianHit'), 'rma': ('Point',)}
PROTOCOL = REPO/'research/protocols/20261219_history_only.md'
OUT = ROOT/'reports/E49'
def folder(seed):
    return ROOT/f'models/E49/{seed}'
def model(seed,method):
    return folder(seed)/'models'/method
def raw(seed,method,split):
    return ROOT/f'raw/E49-{seed}-{method}-{split}.npz'
def teacher(seed):
    return REPO/f'runs/darkpoint_order_1216/raw_s{seed}/teacher'
