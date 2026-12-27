"""Post-hoc cross-checks on stored E153 data. No training or simulator."""
import numpy as np
from flax import serialization
from matched_spec import *

def audit():
    assert E==153
    lines=['# E153 사후 검산','',
        '같은 4,000개 짝지은 지도×시드 재표집을 비용에도 적용했다. 회차 예산이 0이고 비용은 이진이므로 위반율 차이(%p)는 비용 차이의 100배다. 성공률과 위반율 차이는 %p 단위다. 다중비교 미보정.','',
        '|분할|Target의 대조군|성공률 차이|평균 Cost 차이|위반율 차이|위반율 차이 95% 구간|',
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
    lines+=['','## 실제 코드의 최대 오차 재계산','',
            '학습된 비용 예측과 실제 발생 비용의 불일치를 CPU로 다시 구했다. 첫 실패 후 첫 성공 전 이력만 집계한다. 두 종류의 오탐은 같은 이력에서 중복될 수 있다.','',
            '|분할|이력 수|실제 통로도 배제|비용 발생을 놓친 이력|비용이 없는데 예측한 이력|','|---|---|---|---|---|']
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
