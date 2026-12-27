"""Post-discovery coupling. Only observed first-hit features enter the shared gate."""
import json
from hashlib import sha256
from itertools import product
import numpy as np
from e49_specs import ROOT, REPO, N, K, H, SEEDS, model, teacher
from e50_specs import raw as archived
from p0_design import perturbations

ES = 2026122468
OUT = ROOT/'reports/E68'
PROTOCOL = REPO/'research/protocols/20261219_temporal_noise.md'
KINDS = {'fm':'FM', 'gaussian':'Gaussian'}
ACTORS = ('Frozen','Adapt')
RHOS = {'Base':0., 'Hold':1., 'R95':.95, 'R99':.99}
MODES = (*RHOS, 'Safe', 'Gate')
GATE = OUT/'gate.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def actor(s, a, kind):
    return ROOT/f'models/E66/s{s}/{KINDS[a]}{kind}.msgpack'


def raw(s, a, kind, sp):
    return ROOT/f'raw/E68-{s}-{a}-{kind}-{sp}.npz'


def shifts(sp):
    return perturbations(ES + (sp=='OOD'), 'Mix')


def first_hit(r):
    return np.where(r.any(1), r.argmax(1), K)


def coupled(noise, first, rho):
    """Unchanged prefix including first success. No hit means fresh innovations throughout."""
    seq = noise.copy()
    for k in range(1,K):
        use = first < k
        seq[use,k] = rho*seq[use,k-1] + np.float32(np.sqrt(1-rho*rho))*noise[use,k]
    return seq


def features(first, length, cost, budget):
    lane = np.arange(len(first))
    k = first.clip(max=K-1)
    c = cost[lane,k]
    X = np.column_stack([np.ones(len(first)), (k+1)/K, length[lane,k]/H,
                         np.minimum(c/budget,3), c>budget, budget/50])
    X[first >= K] = 0
    return X


def decisions(first, x, coef):
    return np.stack([(first<K-1)&(x[:,4]==0), (first<K-1)&(x@coef>0)])


def fit_gate():
    receipt = json.loads((ROOT/'reports/E50/check.json').read_text())['sha256']
    data, inputs = [], {}
    for s,a in product(SEEDS,KINDS):
        path = archived(s,a,'ID','Mix')
        inputs[path.name] = digest(path)
        assert inputs[path.name] == receipt[path.name]
        with np.load(path) as d:
            assert list(d['methods'][:2]) == [KINDS[a]+m for m in ('Base','Hold')]
            r,c,l,b = (d[k] for k in ('reward','cost','length','budget'))
            first = first_hit(r[0])
            assert np.array_equal(first, first_hit(r[1]))
            valid = first<K-1
            x = features(first,l[0],c[0],b)
            value = r[:2].astype(float)-(c[:2]>b[:,None])
            delta = value[1]-value[0]
            later = np.arange(K)>first[:,None]
            y = (delta*later).sum(1)/later.sum(1).clip(min=1)
            data.append(np.column_stack([x[valid],y[valid]]))
    arr = np.concatenate(data)
    x,y = arr[:,:-1],arr[:,-1]
    coef = np.linalg.solve(x.T@x+np.diag([0,1,1,1,1,1]),x.T@y)
    return dict(inputs=inputs,rows=len(y),coef=coef.tolist(),protocol=digest(PROTOCOL))


if __name__=='__main__':
    assert digest(PROTOCOL)==digest(OUT/'registered.md')
    fitted = fit_gate()
    if GATE.exists():
        assert json.loads(GATE.read_text())==fitted
    else:
        GATE.write_text(json.dumps(fitted,indent=2)+'\n')
    print(fitted)
