"""Secondary E16 checks requested after independent review. Not part of the decision rule."""
from score import ROOT,SEEDS,csvfile,interval
import numpy as np

def check():
    assert np.isin(np.load(ROOT.parent/'alchemy_p9_1216/control.npz')['t'],np.arange(8)).all()
    output=[]
    for sp in ['ID','OOD']:
        dd=[]
        for seed in SEEDS:
            a=np.load(ROOT/'reports/E16'/f'{seed}-{sp}.npz')
            z=np.load(ROOT/'raw'/f'E16-{seed}-{sp}.npz')
            assert (z['length']==2).all()
            p=a['prob']
            diff=(p[-1]-p[-2])*(z['r'][1]-z['r'][0]).sum(-1)
            dd.append(diff)
            cor=np.corrcoef(a['info'],a['instant'])[0,1]
            output.append(dict(split=sp,seed=seed,correlation=cor,delta_total=diff.mean()))
        lo,hi=interval(np.stack(dd),'E16')
        for row in output[-3:]:
            row.update(pooled_low=lo,pooled_high=hi)
        print(sp, np.mean([r['correlation'] for r in output[-3:]]),np.mean(dd),lo,hi)
    csvfile(ROOT/'reports/E16/secondary.csv',output)
if __name__=='__main__':check()
