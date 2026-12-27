"""Cross-check all common endpoints and self-contained viewer data against local reports."""
from audit_cross_task import D,f
import json, pandas as pd, numpy as np
s=pd.read_csv(D/'scores.csv')
c=pd.read_csv(D/'episodes.csv')
d=pd.read_csv(D/'deltas.csv')
js=(D/'viewer.html').read_text().split('const [meta,methods,data]=')[1].split(';\nconst el')[0]
meta,methods,data=json.loads(js)
assert len(data)==len(s) and len(meta)==11
sc=s.set_index(['id','split','seed','method'])
cnt=0
for i,e in f.ENV.items():
    assert set(f.METHODS)<=set(methods[str(i)])
    k=f.TASKS[e][2]
    for sp in f.SPLITS:
        for m in methods[str(i)]:
            for seed in ['mean',*map(str,f.SEEDS)]:
                series=data[f'{i}/{sp}/{seed}/{m}']
                assert len(series)==k
                row=sc.loc[i,sp,seed,m]
                np.testing.assert_allclose(np.array(series[-1],float)[[4,5,7,8]],[row.R,row.S,row.C,row.V],atol=1e-5,rtol=1e-6)
        lines=(f.ROOT/f'reports/E{i}.md').read_text().split(f'## {sp}\n')[1].split('\n')
        for m in f.METHODS:
            item=next(l for l in lines if l.startswith('|'+m+'|')).split('|')
            row=sc.loc[i,sp,'mean',m]
            raw=[float(v) if v!='—' else np.nan for v in item[2:8]]
            np.testing.assert_allclose(raw,[row.R,row.C,row.V,row.S,row.D,row.post],atol=.0006,rtol=1e-6)
            cnt+=1
    base=pd.read_csv(f.out(i)/'paired.csv')
    for x in base.itertuples():
        b=d[(d.id==i)&(d.split==x.split)&(d.A==x.method)&(d.B==x.reference)]
        if len(b)==0:continue
        r=b.iloc[0]
        metric={'success':'succ','cost':'cost','violation':'viol','return':'s'}[x.metric]
        np.testing.assert_allclose([r[metric+str(seed)] for seed in f.SEEDS],[x.s42,x.s43,x.s44],rtol=1e-5,atol=1e-4)
print('verified',cnt,'common endpoints,',len(data),'curves,',len(c),'points,',len(d),'paired rows')
