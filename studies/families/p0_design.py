"""Shared paired scenarios across the three post-E36 diagnostics."""
import numpy as np

ES = 2026122437
N, K, H = 256, 20, 75
SEEDS = (42,43,44)
POLICIES = ('Student','SCARED')
MODES = ('Base','Replay','Retrieve','Gate','Risk','Rotated','Tangent')
ARMS = {
    'E37': [(cond, mode) for cond in ('Mix','Yaw','XY','Gain','Fixed') for mode in MODES[:2]],
    'E38': [('Mix', mode) for mode in MODES[:4]],
    'E39': [('Mix', mode) for mode in ('Base','Risk','Rotated','Tangent')],
}

def perturbations(stream, condition):
    rng = np.random.default_rng([ES,stream,37])
    shape = (N,K-1)
    angle = rng.uniform(-np.pi,np.pi,shape)
    radius = .10*np.sqrt(rng.uniform(size=shape))
    yaw = np.deg2rad(rng.uniform(-10,10,shape))
    xy = np.stack([np.cos(angle),np.sin(angle)],-1)*radius[...,None]
    gain = rng.uniform(.85,1.15,(*shape,2))
    offset = np.zeros((N,K,3), np.float32)
    gains = np.ones((N,K,2), np.float32)
    if condition in ('Mix','XY'):offset[:,1:,:2] = xy
    if condition in ('Mix','Yaw'):offset[:,1:,2] = yaw
    if condition in ('Mix','Gain'):gains[:,1:] = gain
    return offset,gains


def order(seed):
    # Interleave hypotheses across seeds without repeating shared controls.
    first = [('Mix','Base'),('Mix','Replay')]
    groups = [ARMS['E37'][2:4],ARMS['E38'][2:],ARMS['E39'][1:]]
    i = seed-42
    return first + sum(groups[i:]+groups[:i],[]) + ARMS['E37'][4:]
