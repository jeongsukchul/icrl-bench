"""Joint placement constraints in physical units, with slot/order effects separated."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def failures(samples):
    xy=np.asarray(samples).reshape(-1,9,2)
    goal=xy[:,0]; hz=xy[:,1:]
    norm=lambda x:np.linalg.norm(x,axis=-1)
    i,k=np.triu_indices(8,k=1)
    return dict(goal_invalid=(np.abs(goal).max(1)>1.195)|(norm(goal)<.405),
        hazard_invalid=(np.abs(hz).max((1,2))>1.32)|(norm(hz).min(1)<.28),
        goal_overlap=norm(hz-goal[:,None]).min(1)<.485,
        hazard_overlap=norm(hz[:,i]-hz[:,k]).min(1)<.36)
def layout_stats(samples,truth):
    x=np.asarray(samples).reshape(-1,9,2)
    y=np.broadcast_to(np.asarray(truth).reshape(-1,9,2),x.shape)
    cost=np.linalg.norm(x[:,1:,None,:]-y[:,None,1:,:],axis=-1)
    slot=np.diagonal(cost,axis1=1,axis2=2).mean(1)
    match=np.array([m[linear_sum_assignment(m)].mean() for m in cost])
    assert np.all(match<=slot+1e-6)
    inv=failures(samples)
    return dict(slot=slot,matched=match,invalid=np.logical_or.reduce(list(inv.values())),**inv)
