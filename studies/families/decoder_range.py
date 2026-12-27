"""Post hoc marginal coverage on DarkPoint training values. No changes to predictions."""
from decoder_spec import *
import numpy as np
import json

def main():
    ids=json.loads((ROOT.parent/'transfer_interventions_1217/estimator/inputs/split.json').read_text())['train']
    with np.load(REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz') as f:
        train=f['layout'][ids].reshape(-1,18)/1.5
    lo,hi=train.min(0),train.max(0)
    def metrics(pred,y):
        outside=(pred<lo)|(pred>hi)
        err=abs(pred-y)
        clipped=abs(np.clip(pred,lo,hi)-y)
        return [x[...,sl].mean() for sl in [slice(0,2),slice(2,None)] for x in (outside,err,clipped)]
    lines=['# DarkPoint · Fraction outside the training coordinate range','',
           'Post hoc diagnostic. The minimum and maximum of each coordinate were obtained from the 648 training maps. Only the same worlds of the ASTEROIDFull first success episode were used. The 16 hazard coordinates follow the stored order. Out of range is the fraction of individual coordinates. Clipped MAE is a sensitivity analysis computed after clipping the decoder output to that range and was not used for the experiment verdict. Lying inside the coordinate range does not guarantee an actually feasible map.','',
           '|Split|Representation|Input|Goal out|Goal MAE|Goal clipped MAE|Hazard out|Hazard MAE|Hazard clipped MAE|','|'+'---|'*9]
    for sp,v in itertools.product(SPLITS,CASES):
        for h in ['actual coordinates','ground-truth code',*HEADS]:
            if h=='actual coordinates' and v!=CASES[0]:continue
            rows=[]
            for s in SEEDS:
                with np.load(raw(E,s,name(80,v,h if h in HEADS else 'Gaussian'),sp)) as f:
                    ix=f['ASTEROIDFull_index']
                    c=f['ASTEROIDFull_context'][ix,None]
                    pred=(c if h=='actual coordinates' else f['reconstructed'][ix,None] if h=='ground-truth code'
                          else f['ASTEROIDFull_draws1'][:,0])
                    rows.append(metrics(pred,c))
            a,b,d,e,g,k=np.mean(rows,0)
            lines.append(f'|{sp}|{v}|{h}|{a:.2%}|{b:.4f}|{d:.4f}|{e:.2%}|{g:.4f}|{k:.4f}|')
    (D/'ranges.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
