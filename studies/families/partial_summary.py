"""Incremental view of finalized reports, no new simulations. Unknown-field check is post hoc."""
import json,sys,time
from itertools import product
import numpy as np
from partial_spec import *

def truth(i,w):
    if i==136:
        with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as f:return f['physics'][w]
    if i==137:return np.c_[np.eye(3)[w[:,0].astype(int)],w[:,1]]
    if i==138:return w.reshape(len(w),18)/1.5
    if i==139:return w.reshape(len(w),6)/.195

def shared_prefix(i,head,sp):
    arms0=('Write','Input','Cond')
    chunks=[]
    for s in SEEDS:
        codes={}
        for a in arms0:
            with np.load(result(i,s,a+head,sp)) as f:
                z=f['executed']
                mask=f['mask']
                if a=='Write':
                    first=mask.any(-1).argmax(1)
                    ix=np.arange(len(first)),first
                    known=mask[ix]
                    target=truth(i,f['world'])
                else:
                    np.testing.assert_array_equal(mask[ix],known)
                    np.testing.assert_allclose(z[ix][known],codes['Write'][known],atol=1.e-6)
                codes[a]=z[ix]
        take=known.any(-1)&~known.all(-1)
        def mse(a):return (((codes[a]-target)**2*(~known)).sum(1)/np.maximum(1,(~known).sum(1)))[take]
        chunks.append(np.stack([mse(a) for a in arms0],1))
    y=np.concatenate(chunks,0)
    return len(y),y.mean(0) if len(y) else [np.nan]*3

def build(done):
    directory=REPO/'research/evidence/20261220_partial'
    directory.mkdir(exist_ok=True,parents=True)
    text=['# Preserving confirmed values and re-estimating unconfirmed components','',
          'Seeds 42·43·44. Only complete reports are included. Incomplete ones are marked as waiting. All histories are kept across episodes. The budget is reset every episode.',
          'Free predicts everything every episode, Write inserts the fixed values after predicting everything, Input feeds the fixed values and inserts them after predicting everything, and Cond predicts only the unconfirmed part. Weights and noise are shared within the same estimator. XLand only compares separating the public goal linear term.',
          '[Protocol](../../protocols/20261220_partial_context.md) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench) · [existing First results](../20261220_retention/README.md)','',
          'In Darkroom10 both goal dimensions are confirmed after the first reward. No unknown dimension remains afterwards, so Write·Input·Cond of the same policy are identical. Training was not repeated. [E133](../../../runs/track_a_1215/families_1218/reports/E133.md) · [all episodes](../../../runs/track_a_1215/families_1218/reports/E133/episodes.md)','']
    appendix=['## Error right after the first partial confirmation · post-hoc diagnostic','',
              'Only cases where some components were first observed in the previous episode and unknown components still remain are included. Within the same estimator and the same training seed, the code that decided the previous action and the first fixed values are identical. The value is the squared error per normalized coordinate between the executed sample and the ground truth for the still-unknown coordinates. It cannot be interpreted as a calibration or multimodality metric of the predictive distribution. The denominator is task·seed pairs over 3 seeds, not the number of independent tasks. The valid set also differs per estimator.',
              '','|Task|Split|Method|Pairs|Write|Input|Cond|','|'+'---|'*7]
    for i,e in ENV.items():
        task=TASKS[e][0]
        text.append(f'## E{i} {task}')
        if i not in done:
            text+=['','Waiting for verification','']
            continue
        root='../../../runs/track_a_1215/families_1218/reports/E'+str(i)
        rawlines=out(i).joinpath('draft.md').read_text().splitlines()
        text+=['',*rawlines[2:6],f'[Verdict and individual W&B links]({root}.md) · [all episodes]({root}/episodes.md) · [per seed]({root}/seeds.md)','']
        table=[l for l in rawlines if l.startswith('|')]
        levels={tuple(l.split('|')[1:3]):l.split('|')[3:6] for l in table}
        for sp in SPLITS:
            text+=['### '+sp,'','Cells are cumulative Return / mean Cost / episode violation rate (%). A dash marks tasks without a budget.','',
                   '|Method|'+'|'.join(arms(i))+'|','|'+'---|'*(1+len(arms(i)))]
            for h in HEADS:
                text.append('|'+h+'|'+'|'.join(' / '.join(levels[sp,a+h]) for a in arms(i))+'|')
                if i!=140:
                    count,vals=shared_prefix(i,h,sp)
                    appendix.append(f'|{task}|{sp}|{h}|{count}|'+ '|'.join(f'{a:.5f}' for a in vals)+'|')
            text+=['',' · '.join(m+' '+' / '.join(levels[sp,m]) for m in DIRECT),'']
        text+=['|Split|Difference|Δ Return|World 95%|42 / 43 / 44|Δ mean Cost|Δ violation rate %p|','|'+'---|'*7]
        text+=[l for l in table if ' − ' in l and l.split('|')[2].startswith('Cond') and (' − Write' in l or ' − Whole' in l or ' − Input' in l)]
        text.append('')
    path=directory/'README.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(text+appendix)+'\n')
    tmp.replace(path)
    print('published',path,done,flush=True)

if __name__=='__main__':
    last=None
    for _ in range(900):
        done=[i for i in ENV if out(i).with_suffix('.md').exists()]
        if last!=done:build(done)
        last=done
        if len(done)==len(ENV) or '--follow' not in sys.argv:break
        time.sleep(15)
