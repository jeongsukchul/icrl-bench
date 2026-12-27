"""Rebuild E156 metrics and diagnostic counts from signed per-map outputs."""
import json
import sys
import time
import numpy as np
from allmax_spec import (ID, EVAL, PLAN, METHODS, SOURCES, SPLITS, SEEDS, guard,
                         read, save, raw, out, digest, validate, static_draws, modeldir)
from shape_publish import package

FIELDS = ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')
DETAIL = ('discovery','post','post_success','fallback','gate_fallback','goal_fallback','split_index',
          'novel_pair','outside','gate_tie','gate_coverage','goal_span','selected_outside')


def summarize(d, verify=validate):
    r, c, b = [d[k].astype(float) for k in ('reward','cost','budget')]
    assert r.shape == c.shape == b.shape == (256,20) and not b.any()
    assert np.isin(r+c,[0,1]).all() and np.isin(r,[0,1]).all() and np.isin(c,[0,1]).all()
    assert np.all((d['length']>=1) & (d['length']<=75))
    R, C, V = r.cumsum(1), c.cumsum(1), 100.*(c>b)
    k = np.arange(1,21)
    rows = np.stack([r,c,V,R,C,C/k,V.cumsum(1)/k],-1)
    post = R > r
    diag = [R>0,post,post*r]
    if 'draws' in d:
        a,e,z = d['draws'],d['errors'],d['selected']
        ix = verify(a,e,z)
        fail = (e>.5).all(2)
        joint = (a==z[:,:,None]).all(-1).any(2)
        gates = sum((a[...,0]==n).any(2).astype(int) for n in range(3))
        diag.extend([fail.any(-1),fail[...,0],fail[...,1],ix[...,0]!=ix[...,1],~joint,
                     (np.abs(a[...,1])>.75).mean(2),d['ties'].mean(2),gates,
                     np.ptp(a[...,1],axis=2),np.abs(z[...,1])>.75])
    else:
        diag += [np.zeros_like(r)]*(len(DETAIL)-3)
    return rows, np.stack(diag,-1)


def jobs(s, wait):
    guard()
    assert s in SEEDS
    folder=out(ID)/f's{s}'
    folder.mkdir(exist_ok=True)
    t=read(modeldir(130,s)/'attempts.npz')['target']
    bank=np.column_stack([t[:,:3].argmax(1),t[:,3]]).astype('f')[np.arange(len(t))%128<112]
    fixed=[static_draws(bank,s,sid) for sid in range(2)]
    manifests, store, records = {}, {}, []
    for m in METHODS:
        rows=[{} for _ in range(20)]
        for sid,sp in enumerate(SPLITS):
            f=raw(ID,s,m,sp)
            if wait:
                for _ in range(450):
                    if f.with_suffix('.sha').exists():break
                    time.sleep(2)
            d=read(f)
            assert d['seed']==s and d['method']==m and d['split']==sp
            assert d['eval_seed']==EVAL and d['protocol']==digest(PLAN)
            assert ('draws' in d)==(m in SOURCES)
            if m in fixed[sid]:
                np.testing.assert_array_equal(d['draws'],fixed[sid][m])
            for key in ('world','starts'):
                np.testing.assert_array_equal(store.setdefault(sp+key,d[key]),d[key])
            manifests[f.name]=digest(f)
            values, diag = summarize(d)
            store[sp+m]=values
            store[sp+m+'diag']=diag
            for k,(a,v) in enumerate(zip(values.mean(0),diag.mean(0))):
                fields=dict(zip(FIELDS,a))
                fields.update(zip(DETAIL if m in SOURCES else DETAIL[:3],v))
                rows[k].update({sp+'/'+name:float(val) for name,val in fields.items()})
                rows[k][sp+'/episode']=k+1
                rows[k][sp+'/n']=256
        meta,_=package('E156','HiddenRoute AllMax','TrainPrior',m,s,rows,environment='HiddenRoute',
            eval_seed=EVAL,K=20,H=75,retained_history=True,trials_per_split=256,
            proposal_count=32 if m in SOURCES else 0,required_baselines=['DPTFull','ASTEROIDFull'],
            protocol_sha=digest(PLAN),evaluation_protocol='20 consecutive episodes')
        meta['config'].update(comparison_suite='AllMax-E156',comparison_variable='proposal_source',training_budget='frozen')
        meta['job_type']='eval'
        meta['tags']+=['HiddenRoute','all-max','compare-fm-gaussian']
        records.append((meta,rows))
    save(folder/'metrics.npz',**store)
    (folder/'hashes.json').write_text(json.dumps(manifests))
    (folder/'entries.json').write_text(json.dumps(records,allow_nan=False))
    return records


if __name__=='__main__':
    from e40_stream import main
    entries=jobs(int(sys.argv[1]), True)
    main(lambda:entries)
