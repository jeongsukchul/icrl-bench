"""Check the goal KDE detector and joint geometry code on explicit nulls."""
from e30_density import score,D
from e30_layout import failures
import numpy as np
from common import write

def controls():
    seed=2026122430
    rng=np.random.default_rng([seed,902])
    with np.load(D/'draws-fm-42.npz') as f:
        layouts=f['layout'].reshape(-1,9,2)
    assert len(layouts)==82 and not any(x.any() for x in failures(layouts).values())
    permuted=layouts.copy()
    permuted[:,1:]=permuted[:,1:][:,::-1]
    assert not any(x.any() for x in failures(permuted).values())
    mixed=np.empty((256,82,9,2))
    for i in range(256):
        for j in range(9):mixed[i,:,j]=layouts[rng.permutation(82),j]
    vals=failures(mixed)
    freq={k:float(v.mean()) for k,v in vals.items()}
    freq['valid']=float(1-np.logical_or.reduce(list(vals.values())).mean())
    noise=rng.normal(size=(256,512,2))
    rows=[]
    for width in (.12,.28):
        for sep in (0.,.50,.80,1.2):
            count=0
            for z in noise:
                points=width*z
                points[:256,0]+=sep/2
                points[256:,0]-=sep/2
                count+=int(all(score(points,np.zeros(2),b)[0] for b in (.10,.15)))
            rows.append((width,sep,count))
    write(D/'controls.json',seed=seed,stream=902,repetitions=256,xy=rows,slot_shuffle=freq)
    lines=['# E30 · Additional checks','',
        'A diagnostic code check performed after seeing the results. Both checks used a separate stream 902 of evaluation random seed 2026122430. Training and rollout verdicts were not changed.','',
        '## Map layout conditions','',
        f"The 82 actual held-out maps and the 82 maps with the hazard zone numbers reversed on the same maps were all valid. The marginal distribution of coordinate pairs was kept as is and each of the 9 positions was independently permuted across tasks. Over 256 repeats × 82, the fraction of valid maps was {freq['valid']:.2%} and violations of the minimum spacing between hazard zones were {freq['hazard_overlap']:.2%}. This check is a marginal-distribution control using measured coordinates and is distinct from samples of the training distribution or the posterior.",'',
        '## Goal separation detection','',
        '256 samples each were generated from two isotropic normal distributions with the same standard deviation. A center spacing of 0 is unimodal. Each condition was repeated 256 times. The same two smoothing widths and separation criteria as the original were applied. This check applies only to the 2D goal marginal distribution.','',
        '|Within-cluster standard deviation m|Goal center spacing m|Detections|Detection rate|','|---:|---:|---:|---:|']
    for w,s,n in rows:lines.append(f'|{w:.2f}|{s:.2f}|{n}/256|{n/256:.2%}|')
    (D/'controls.md').write_text('\n'.join(lines)+'\n')
    print(freq,rows)
if __name__=='__main__':controls()
