"""Read only. Display complete three-seed arms without filling pending cells."""
from e50_report import *
from e49_summary import fmt,intervals
def show(reset,sp):
    print(reset,sp,flush=True)
    scores={};ids=set()
    for a in ARMS:
        if not all(raw(s,a,sp,reset).exists() for s in SEEDS):
            print('pending',a)
            continue
        for s in SEEDS:
            data,env,_,_=verify(s,a,sp,reset)
            ids.add(env)
            for m,v in data.items():
                scores.setdefault(m,[]).append(np.stack((v['return'].sum(1),v['cost'].mean(1),
                    v['violation'].mean(1),v['length'].mean(1),v['discovered'][:,-1]),-1))
    assert len(ids)<=1
    for name,values in scores.items():
        mean=np.mean(values,axis=(0,1))
        print(name,fmt(mean),'exposure %.4f disc %.2f'%(mean[1]/mean[3],mean[4]))
    if 'GaussianHold' in scores and 'FMHold' in scores:
        for name,ref in [('FMHold','GaussianHold'),('FMHold','FMZ'),('FMHold','FMReplay'),('FMHold','FMRandom'),('FMHold','FMBase'),('GaussianHold','GaussianBase'),('DID','Base')]:
            if name=='DID':
                delta=np.subtract(scores['FMHold'],scores['GaussianHold'])-np.subtract(scores['FMBase'],scores['GaussianBase'])
            else:delta=np.subtract(scores[name],scores[ref])
            print(name,ref,fmt(delta.mean((0,1))),delta[:,:,0].mean(1).round(2))
if __name__=='__main__':
    import sys
    for k in (sys.argv[1:] or RESETS):
        for sp in SPLITS:show(k,sp)
