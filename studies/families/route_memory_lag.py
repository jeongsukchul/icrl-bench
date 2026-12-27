"""Exploratory fixed-cohort analysis at equal lags since the first hit."""
from route_memory_report import D,load,SEEDS,SPLITS,KINDS,np
def build():
    lines=['# Change of the fixed group after the first success · post-hoc diagnostic','',
           'E120 training 42·43·44, evaluation 2026122478. 256 tasks each for ID·OOD, K20 H75, full history kept, budget 0 every episode. Fixed to seed and task pairs where both methods succeeded by episode 10. Comparison is relative to the first success time τ of each method, and the absolute episodes can differ. Included after failures as well. Since this is a selected group, it is not used for the overall performance verdict.',
           'The corridor-side error is the y estimate minus the actual goal y, multiplied by the sign of the direction to the actual corridor center. Positive means biased toward the corridor. The ground truth is used only for diagnosis.','',
           '|Split|Method|Tasks×seeds|After τ|Episode Return|Mean cost|Violation %|Timeout %|y MAE|Corridor-side error|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sp in SPLITS:
        def arr(m,k):return np.stack([load(s,m,sp)[k] for s in SEEDS])
        tau={k:np.where(arr('Project'+k,'success'),np.arange(20),20).min(-1) for k in KINDS}
        i,w=np.where(np.maximum(*tau.values())<10)
        for kind in KINDS:
            for arm in ('Project','Memory'):
                m=arm+kind
                world=arr(m,'world')[i,w]
                direction=np.sign((world[:,0]-1)*.6-world[:,1])
                for lag in [1,2,3,5,10]:
                    index=(i,w,tau[kind][i,w]+lag)
                    r,c=[arr(m,key)[index].mean() for key in ('reward','cost')]
                    err=arr(m,'z')[index][:,3]-world[:,1]
                    lines.append(f'|{sp}|{m}|{len(i)}|{lag}|{r:.4f}|{c:.4f}|{c*100:.2f}|{100*(1-r-c):.2f}|{abs(err).mean():.4f}|{(err*direction).mean():+.4f}|')
    (D/'lag.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':build()
