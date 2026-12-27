"""Descriptive contrasts across shared E18 tasks and E10 paired returns. No new rollouts."""
import numpy as np
from audit_gate import components, endpoints
from audit_transfer import raw, save, SEEDS, SPLITS


def within_task(d, miss):
    # Residualize both arrays by training seed and task. Balanced panel.
    def demean(x):
        return x - x.mean(0, keepdims=True) - x.mean(1, keepdims=True) + x.mean()
    w = demean(miss.astype(float))
    slope = np.sum(w * demean(d)) / np.sum(w**2)
    # Independently check the normal equations using the raw residual.
    np.testing.assert_allclose(np.sum(w * (d - slope * miss)), 0, atol=1e-8)
    return slope


def interactions(split, first):
    data, seen = map(np.stack, zip(*(components(s,split,first) for s in SEEDS['E18'])))
    diff = endpoints(data[:,1,:,5:]) - endpoints(data[:,0,:,5:])
    for drop in [None, *SEEDS['E18']]:
        ix = np.array([s != drop for s in SEEDS['E18']])
        miss = ~seen[ix]
        record = dict(split=split, prefix=first, omitted_seed=drop or 'none',
                      changing_tasks=int((miss.any(0) & ~miss.all(0)).sum()))
        for j,k in enumerate(['R','C','V_pp']):
            record[k] = within_task(diff[ix,:,j], miss)
        yield record


def actions(split,student,seed):
    with np.load(raw('E10', seed, split, student)) as z:
        methods = list(z['methods'])
        x,y = map(methods.index, ('resample','exchange'))
        d = z['reward'][x].astype(float).sum(1) - z['reward'][y].astype(float).sum(1)
        assert d.shape == (256,)
        return dict(split=split,student=student,seed=seed,wins=int((d>0).sum()),
                    ties=int((d==0).sum()),losses=int((d<0).sum()),
                    delta_R=d.mean(),mean_abs_delta_R=np.abs(d).mean())


if __name__ == '__main__':
    save('task_interaction.csv',[r for sp in SPLITS for p in 'GF' for r in interactions(sp,p)])
    save('paired_returns.csv',[actions(sp,student,s) for sp in SPLITS
                               for student in ('goal','raw') for s in SEEDS['E10']])
