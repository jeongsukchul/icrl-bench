"""Post-hoc E19 readback only. No new probe, no optimization, no change to the registered test."""
import numpy as np
from config_next import *
from tables import read_rows, table

def audit():
    folder=ROOT/'reports/E19'
    info=read(folder/'verified.json')
    check=read_rows(folder/'checks.csv')
    warning=[r for r in check if r['probe']=='h' and float(r['goal_mse'])>float(r['constant_mse'])]
    detail=[]
    for tag in ['goal','raw']:
        for s in SEEDS['E19']:
            for sp in SPLITS:
                path=output('E19',s,sp,tag)
                assert sha(path)==info['files'][path.name]
                with np.load(path) as f,np.load(folder/f'paired-{tag}-{s}-{sp}.npz') as paired:
                    estimates=f['z'].astype(float)
                    target=f['truth'].astype(float)[:,None]
                    donor=paired['donor']
                    active=paired['keep']
                    seen=f['seen']
                    early=paired['mask']
                    assert np.array_equal(donor>=0,active)
                    other=estimates[donor.clip(min=0),np.arange(20)]
                    def error(x):
                        return np.mean((x-target)**2,axis=-1)
                    for label,mask in [('k1',active&(np.arange(20)==0)),('pre2to5',early),
                            ('pre6to20',active&~seen&(np.arange(20)>=5)),('post6to20',active&seen&(np.arange(20)>=5))]:
                        count=mask.sum(1)
                        valid=count>0
                        avg=lambda x:np.mean((x*mask).sum(1)[valid]/count[valid])
                        detail.append(dict(split=sp,seed=s,student=tag,subset=label,n=valid.sum(),rows=mask.sum(),
                            mse=avg(error(estimates)),donor_mse=avg(error(other)),zero_mse=avg(error(np.zeros_like(other)))))
    table(folder/'direct_z_readback.csv',detail)
    info['warnings']={'history_worse_than_dev_average':len(warning),'history_conditions':12,
                      'after_discovery':'Probe trained exclusively on pre-discovery episodes 2–5. Later scores are extrapolation.'}
    info['exploratory']={'direct_z_readback.csv':sha(folder/'direct_z_readback.csv')}
    store(folder/'verified.json',info)
    for tag in ['goal','raw']:
        for sp in SPLITS:
            for label in ['pre2to5','pre6to20','post6to20']:
                x=[a for a in detail if (a['student'],a['split'],a['subset'])==(tag,sp,label)]
                print(tag,sp,label, *(round(np.mean([r[k] for r in x]),3) for k in ('mse','donor_mse','zero_mse')))
if __name__=='__main__':audit()
