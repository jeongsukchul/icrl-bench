"""First-success comparison by estimator and decoder. Uses validated seed tables."""
from decoder_spec import *
import numpy as np

def summary():
    lines=['# E126 · Estimation and action decoding right after the first successful episode','',
           'Averaged over the 32 sample errors per world, then the successful worlds per seed, then the valid training seeds. Each cell is **goal MAE / action MAE / auxiliary metric**. The auxiliary metric is corridor accuracy (↑) in HiddenRoute and hazard-coordinate MAE (↓) in DarkPoint. Cases without a success history were excluded. A * marks cases that did not pass the ground-truth code decoding or active-dimension baseline, so the conclusion for that representation is on hold. Actions were measured on 16 common observations and no policy was trained.','']
    data={}
    for row in (D/'seeds.md').read_text().splitlines():
        a=row.split('|')[1:-1]
        if len(a)!=19 or a[6]!='1' or int(a[7])==0:continue
        data.setdefault(tuple(a[:5]),[]).append([float(a[i]) for i in [8,18,15]])
    bad=set()
    for row in (D/'codec.md').read_text().splitlines():
        a=row.split('|')[1:-1]
        if len(a)==12 and a[0] in TASK.values() and (a[9]!='pass' or int(a[5])==0):
            bad.add(tuple(a[:3]))
    for src,t,split in itertools.product(('ASTEROIDFull','DPTFull'),TASK.values(),SPLITS):
        lines.extend([f'## {t} · {split} · {src}','','|Reconstruction target|Gaussian|GMM4|FM|','|---|---:|---:|---:|'])
        for v in CASES:
            vals=[]
            for h in HEADS:
                r=data[t,split,src,v,h]
                assert len(r)==(2 if t=='HiddenRoute' and src=='DPTFull' else 3)
                x,y,z=np.mean(r,axis=0)
                vals.append(f'{x:.3f} / {y:.3f} / '+(f'{z:.1%}' if t=='HiddenRoute' else f'{z:.3f}'))
            lines.append('|'+v+(' *' if (t,split,v) in bad else '')+'|'+'|'.join(vals)+'|')
        lines+=['']
    (D/'summary.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':summary()
