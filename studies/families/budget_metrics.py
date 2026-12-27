"""Validate closed-loop data and expose episode metrics on local W&B."""
import json
import sys
import time
import numpy as np
from allmax_metrics import FIELDS, DETAIL, summarize
from budget_spec import (ID, EVAL, PLAN, CELLS, SPLITS, SEEDS, OLD_PLAN, guard, read,
                         save, file, out, digest, check_choice, priors, name, modeldir)
from shape_publish import package


def generate(s):
    guard()
    assert s in SEEDS
    folder=out(ID)/f's{s}'
    folder.mkdir(exist_ok=True)
    t=read(modeldir(130,s)/'attempts.npz')['target']
    bank=np.column_stack([t[:,:3].argmax(1),t[:,3]]).astype('f')[np.arange(len(t))%128<112]
    fixed=[priors(bank,s,sid) for sid in range(2)]
    manifest=json.loads((out(156)/'check.json').read_text())['sha256']
    manifests, store, records = {}, {}, []
    for m,n in CELLS:
        label=name(m,n)
        reused=n in (0,32)
        rows=[{} for _ in range(20)]
        for sid,sp in enumerate(SPLITS):
            f=file(s,m,n,sp)
            for _ in range(800):
                if f.with_suffix('.sha').exists():break
                time.sleep(2)
            d=read(f)
            assert d['seed']==s and d['method']==m and d['split']==sp
            assert d['eval_seed']==EVAL and d['protocol']==digest(OLD_PLAN if reused else PLAN)
            if reused:assert digest(f)==manifest[f.name]
            else:assert d['count']==n
            assert ('draws' in d)==bool(n)
            if m in fixed[sid]:
                np.testing.assert_array_equal(d['draws'],fixed[sid][m][:,:,:n])
            for key in ('world','starts'):
                np.testing.assert_array_equal(store.setdefault(sp+key,d[key]),d[key])
            manifests[f.name]=digest(f)
            values,diag=summarize(d,lambda a,e,z:check_choice(a,e,z,n))
            store[sp+label]=values
            store[sp+label+'diag']=diag
            for k,(a,v) in enumerate(zip(values.mean(0),diag.mean(0))):
                fields=dict(zip(FIELDS,a))
                fields.update(zip(DETAIL if n else DETAIL[:3],v))
                rows[k].update({sp+'/'+key:float(val) for key,val in fields.items()})
                rows[k][sp+'/episode']=k+1
                rows[k][sp+'/n']=256
        meta,_=package('E157','HiddenRoute AllMax N',name('TrainPrior',n or 32),label,s,rows,
             environment='HiddenRoute',eval_seed=EVAL,K=20,H=75,retained_history=True,trials_per_split=256,
             proposal_count=n,proposal_source=m,required_baselines=['DPTFull','ASTEROIDFull'],
             data_origin='E156' if reused else 'E157',protocol_sha=digest(PLAN),
             evaluation_protocol='20 consecutive episodes')
        meta['config'].update(comparison_suite='AllMaxBudget-E157',comparison_variable='proposal_count',training_budget='frozen')
        meta['job_type']='eval'
        meta['tags']+=['HiddenRoute','all-max','budget-sweep','compare-fm-gaussian']
        records.append((meta,rows))
        yield meta,rows
    save(folder/'metrics.npz',**store)
    (folder/'hashes.json').write_text(json.dumps(manifests))
    (folder/'entries.json').write_text(json.dumps(records,allow_nan=False))


if __name__=='__main__':
    from e40_stream import main
    main(lambda:generate(int(sys.argv[1])))
