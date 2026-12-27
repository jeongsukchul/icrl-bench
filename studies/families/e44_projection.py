"""Exploratory marginal projection shape at t=0 only."""
from e44_stats import *
from scipy.signal import find_peaks
def peaks(x):
    bins=np.linspace(-5,5,601)
    density=np.exp(-.5*((x[:,None]-bins[:,None])/.35)**2).mean(-1)
    return np.array([len(find_peaks(y,prominence=.1*y.max())[0]) for y in density])
records=[]
for task in ('Goal','Full','Raw','darkpoint','Car'):
    for s in range(42,47 if task=='Goal' else 45):
        d=get(task,s)
        q=get('Prior'+task,s)
        z=q['z']
        m=z.mean(0)
        direction=np.linalg.svd(z-m,full_matrices=False)[2][0]
        norm=((z-m)@direction).std()
        projected=(z-m)@direction/norm
        assert peaks(projected[None])[0]==q['peaks'][1,0]
        ref=np.random.default_rng(SEED+s).choice(projected,size=(256,64))
        row=dict(task=task,seed=s,pc1_fraction=float(q['pc_ratio'][0]),peaks=q['peaks'].tolist(),
                 null=float((peaks(ref)>1).mean()),residual=float(q['residual']),delta=float(q['delta'].mean()))
        for method in ('fm','gaussian'):
            p=(d[method][:,0]-m)@direction/norm
            row[method]=float((peaks(p)>1).mean())
        records.append(row)
write(ROOT/'reports/E44/projection.json',records=records)
