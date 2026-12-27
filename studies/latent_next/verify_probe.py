"""Rebuild E19 probes by augmented least squares and verify episode endpoints directly."""
from config_next import *
from tables import read_rows

def build(z):
    prior=np.zeros((256,20),bool)
    prior[:,1:]=np.maximum.accumulate(z['reward'][:,:19],axis=1)>0
    np.testing.assert_array_equal(z['e'][:,:,0],prior)
    g=z['layouts'][:,0].astype('float64')
    rows=[];weights=[]
    for ep in range(1,5):
        live=np.flatnonzero(~prior[:,ep])
        order=sorted(live,key=lambda i:(z['budgets'][i],i))
        for i,d in zip(order,order[1:]+order[:1]):
            assert i!=d
            rows.append((i,ep,d))
    i,k,d=np.array(rows).T
    counts=np.bincount(i)
    w=1/counts[i]
    h,c=z['h'][i,k],z['z'][i,k]
    return i,w/w.sum(),g[i],dict(h=h,z=c,e=z['e'][i,k],hz=np.c_[h,c],h_true=np.c_[h,z['truth'][i]],h_donor=np.c_[h,z['z'][d,k]])

def solve(x,t,w):
    x=x.astype(float)
    mu=np.average(x,axis=0,weights=w)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w))
    sd[sd<1.e-10]=1
    x=(x-mu)/sd
    A=np.column_stack([np.ones(len(w)),x])*np.sqrt(w[:,None])
    B=t*np.sqrt(w[:,None])
    reg=.1*np.eye(A.shape[1])
    reg[0,0]=0.
    theta=np.linalg.lstsq(np.vstack([A,reg]),np.vstack([B,np.zeros((len(reg),2))]),rcond=None)[0]
    return lambda y:theta[0]+((y-mu)/sd)@theta[1:]

def main():
    f=ROOT/'reports/E19'
    rows=read_rows(f/'checks.csv')
    curves=read_rows(f/'curves.csv')
    result=[]
    for s in SEEDS['E19']:
        for tag in ('goal','raw'):
            with np.load(output('E19',s,'dev',tag)) as z:
                _,w,t,x=build(z)
            pred={m:solve(v,t,w) for m,v in x.items()}
            for sp in SPLITS:
                with np.load(output('E19',s,sp,tag)) as z:
                    i,v,y,xx=build(z)
                    r,c,b=z['reward'],z['cost'],z['budgets']
                for m,fn in pred.items():
                    a=next(d for d in rows if (d['student'],d['split'],d['seed'],d['probe'])==(tag,sp,str(s),m))
                    err=((fn(xx[m])-y)**2).mean(1)
                    result.append(abs(float(a['goal_mse'])-np.average(err,weights=v)))
                    assert int(a['test_tasks'])==len(np.unique(i))
                for d in curves:
                    if d['split']!=sp or d['seed']!=str(s) or not d['method'].startswith(tag+'_'):continue
                    k=int(d['k'])
                    np.testing.assert_allclose([float(d[j]) for j in ('cumulative_return','cumulative_cost','mean_cost','cumulative_violation')],
                        [r[:,:k].sum(1).mean(),c[:,:k].sum(1).mean(),c[:,:k].mean(),100*(c[:,:k]>b[:,None]).mean()])
    assert len(result)==72 and max(result)<1.e-8
    store(f/'independent.json',dict(checked=True,refits=36,split_scores=len(result),max_error=max(result),verified_rows=1440))
    print('Verified',len(result),'MSEs; maximum absolute difference',max(result))

if __name__=='__main__':main()
