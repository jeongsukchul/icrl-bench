"""Index selection for completed episode refreshes and their lagged controls."""
import numpy as np

def previous(values,active):
    # Inactive slots have counterfactual draws. They must never enter the lag.
    n=values.shape[0]
    live=active.reshape(n,-1)
    assert live[:,0].all()
    last=np.maximum.accumulate(np.where(live,np.arange(live.shape[1]),0),axis=1)
    take=np.concatenate([last[:,:1],last[:,:-1]],axis=1)
    return values.reshape(n,-1,values.shape[-1])[np.arange(n)[:,None],take].reshape(values.shape)
