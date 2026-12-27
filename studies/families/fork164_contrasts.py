"""Exploratory paired changes to aggregated concordance, all real-code ties get half credit."""
from fork164_report import *
for sp in SPLITS:
    data,prev,alt,same=collect(sp,[])
    nll=np.stack([data[m]['sum_nll'] for m in CODES[:4]],-1)
    r=np.stack([measure(data[m])[0] for m in CODES[:4]],-1)
    i,j=np.array(list(combinations(range(4),2))).T
    dr=r[...,i]-r[...,j]
    diff=(np.abs(dr)>1.e-6)&(np.arange(K)>0)[None,None,:,None]
    def delta(test,compare,mask):
        return stat((.5*np.sign(dr)*(np.sign(test[...,j]-test[...,i])-np.sign(compare[...,j]-compare[...,i]))*mask).sum((2,3)),mask.sum((2,3)))
    simple=np.broadcast_to(np.array([0,0,1,0]),nll.shape)
    print(sp,'shuffled subset',same[0].sum(),'real minus shuffled',*show(delta(nll,alt,diff&same[...,None,None])))
    print(sp,'source only minus NLL',*show(delta(simple,nll,diff)))
