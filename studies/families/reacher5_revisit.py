"""Exploratory episode-to-episode reuse, conditional on reaching a goal slot."""
import numpy as np
from reacher5_report import D,load,SEEDS,SPLITS,arms
def revisit():
    text=['# E118 · Were goals reached in earlier episodes found again','',
          'Post-hoc analysis. Training 42·43·44, evaluation 2026122518, 256 sequences each for ID·OOD, K=3 H=300. History kept across episodes. Budget·cost undefined. Indices reached at least once in earlier episodes are distinguished from indices attempted for the first time. Only cases where acting on that index started are counted, and a case is excluded if the previous goal was achieved on the last transition of the episode so that there was no time to attempt the next goal. The estimation error is computed only once, when that index starts. Shift was also computed with respect to the actual index before selection. Revisited goals may be easier, and visited states and remaining time differ per method.','',
          '|Split|Method|Reached in earlier episodes|Attempts|Success %|Start error m|Within radius %|Steps left|','|---|---|---|---:|---:|---:|---:|---:|']
    for sp in SPLITS:
        for m in arms:
            groups=[[],[]]
            for s in SEEDS:
                a=load(s,m,sp)
                slots=a['slots'].reshape(256,3,300)
                best=np.maximum.accumulate(a['progress'],axis=1)
                for k in [1,2]:
                    for idx in range(5):
                        hit=slots[:,k]==idx
                        for past in [0,1]:
                            i=np.where(hit.any(1)&((best[:,k-1]>idx)==past))[0]
                            t=hit[i].argmax(-1)
                            err=np.full(len(i),np.nan)
                            if a['estimates'].size and m!='Zero':
                                z=a['estimates'][i,t+300*k,2*idx:2*idx+2]*.195
                                err=np.linalg.norm(z-a['world'][i,idx],axis=1)
                            groups[past].append(np.c_[a['progress'][i,k]>idx,err,300-t])
            for group,buf in zip(['not reached','reached'],groups):
                y,e,t=np.concatenate(buf).T
                stat=f'{e.mean():.4f}|{(e<.05).mean()*100:.2f}' if np.isfinite(e).all() else '—|—'
                text.append(f'|{sp}|{m}|{group}|{len(y)}|{100*y.mean():.2f}|{stat}|{t.mean():.1f}|')
    (D/'revisit.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':revisit()
