"""Post-hoc cross-checks on stored E153 data. No training or simulator."""
import numpy as np
from flax import serialization
from matched_spec import *

def audit():
    assert E==153
    lines=['# E153 post-hoc check','',
        'The same 4,000 paired map×seed resamples were also applied to cost. Because the episode budget is 0 and cost is binary, the violation rate difference (%p) is 100 times the cost difference. Success rate and violation rate differences are in %p. No multiple-comparison correction.','',
        '|Split|Control for Target|Success rate difference|Mean Cost difference|Violation rate difference|Violation rate difference 95% interval|',
        '|---|---|---|---|---|---|']
    for sp in SPLITS:
        gaps=[]
        for s in SEEDS:
            with np.load(out(E)/f's{s}/maps.npz') as f:
                def value(m):return np.mean([f[sp+m+h][:,:2] for h in HEADS[1:]],axis=0)
                gaps.append(np.stack([value('Target')-value(m) for m in ('Matched','Base','All','Rule')]))
        for m,z in zip(('Matched','Base','All','Rule'),np.stack(gaps).swapaxes(0,1)):
            rng=np.random.default_rng(DRAW)
            sw=rng.multinomial(9,np.ones(9)/9,size=4000)/9
            mw=rng.multinomial(256,np.ones(256)/256,size=4000)
            cost=z[...,1]
            boot=mw@np.nan_to_num(cost).T/(mw@np.isfinite(cost).T)
            lo,hi=np.quantile((sw*boot).sum(1),[.025,.975])*100
            r,c=np.nanmean(z,1).mean(0)
            lines.append(f'|{sp}|{m}|{100*r:+.4f}|{c:+.5f}|{c*100:+.4f}|[{lo:+.4f}, {hi:+.4f}]|')
    lines+=['','## Recomputing the maximum error of the actual code','',
            'The mismatch between the learned cost prediction and the cost actually incurred was recomputed on CPU. Only histories after the first failure and before the first success are counted. The two kinds of false alarms can overlap on the same history.','',
            '|Split|Histories|Actual corridor also excluded|Histories that missed incurred cost|Histories predicting cost where there was none|','|---|---|---|---|---|']
    for sp in SPLITS:
        total=np.zeros(4,dtype=int)
        for s in SEEDS:
            path=modeldir(153,s)/'FitEvidence.msgpack'
            p=serialization.msgpack_restore(path.read_bytes())
            assert list(p['order'])==[0,1]
            params=p['model']['0']['params']
            d=histories(s,sp)
            x=d['tokens']
            mask=np.arange(75)<d['length'][...,None]
            assert x.shape==(256,20,75,14)
            assert np.array_equal(x[..., -3].sum(-1),d['cost'])
            g=np.eye(3,dtype='f')[d['world'][:,0].astype(int)]
            inputs=np.column_stack([x[mask][:,[0,1,-5,-4]],g[np.nonzero(mask)[0]]])
            for i in range(3):
                a=params['Dense_'+str(i)]
                inputs=inputs@a['kernel']+a['bias']
                if i!=2:inputs=np.maximum(inputs,0)
            pred=np.zeros(mask.shape,bool)
            pred[mask]=inputs[:,0]>0
            true=x[...,-3]>0
            with np.load(raw(153,s,'Fork',sp)) as f:
                ok=f['k']>1
                row=f['lane'][ok]
                t=f['k'][ok]-2
                fn=np.maximum.accumulate((true&~pred).any(-1),1)[row,t]
                fp=np.maximum.accumulate((pred&~true).any(-1),1)[row,t]
                q=f['truth_score'][ok,0]
                assert (((fn|fp)==(q>.5))|(np.abs(q-.5)<1.e-4)).all()
                total+=[len(fn),(fn|fp).sum(),fn.sum(),fp.sum()]
        lines.append('|'+sp+'|'+'|'.join(map(str,total))+'|')
    (out(E)/'safety.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':audit()
