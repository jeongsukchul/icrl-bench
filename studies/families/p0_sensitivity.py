"""Seed sensitivity on the original and fresh models using the same evaluation maps."""
import json
import numpy as np
from p0_spec import (METHODS, HEADS, SEEDS, SPLITS, DIRECT, ES, REPEAT, file, digest,
                     modeldir, report_id, out, PLAN, raw)
from partial_spec import out as original
from results import curves
from commit_report import metrics

def training(i,entry):
    stages={145: [(93,'BC'),(93,'Adapt')]+[(123,'HiddenRoute'+h) for h in HEADS[1:]]+
                 [(137,'Fit'+h) for h in HEADS],
            146: [(81,m) for m in DIRECT],147:[]}
    for stage,m in stages[i]:
        hashes=set()
        for s in (*range(42,45),*SEEDS):
            p=modeldir(stage,s)/(m+'.msgpack')
            info=json.loads(p.with_suffix('.json').read_text())
            assert info['sha']==digest(p) and info['sha'] not in hashes
            hashes.add(info['sha'])
            assert info['protocol']==digest(original(stage)/'registered.md')
            rows=info['rows']
            steps=4000 if stage in (81,93) else 2000
            assert rows[-1]['train/updates']==steps
            if s not in SEEDS:continue
            meta,_=entry(i,'Train'+m,s,rows,[p])
            meta['job_type']='train'
            meta['config'].update(updates=steps,training_budget=f'{steps} updates',
                recipe=stage,comparison_variable='training_seed',model_sha=info['sha'])
            yield meta,rows

def spread(d):
    avg=d.mean()
    loo=(d.sum()-d)/(len(d)-1)
    return f'{avg:+.4f}|{d.std(ddof=1):.4f}|{(d>0).sum()}/{(d<0).sum()}|{loo.min():+.4f} ~ {loo.max():+.4f}'

def interval(effect,groups):
    # One pair of index draws per replicate, shared across all methods.
    rng=np.random.default_rng(ES)
    w=rng.multinomial(groups,np.ones(groups)/groups,size=4000)/groups
    n=len(effect)
    b=rng.multinomial(n,np.ones(n)/n,size=4000)/n
    def fmt(x):
        lo,hi=np.quantile(x,[.025,.975])
        return f'{lo:+.4f} ~ {hi:+.4f}'
    by_map=effect.reshape(n,groups,-1).mean(-1)@w.T
    return fmt(by_map.mean(0))+'|'+fmt((by_map.T*b).sum(1))

def sensitivity(i):
    assert REPEAT
    old=json.loads((original(i)/'check.json').read_text())
    parts={'original 3':slice(3),'new 6':slice(3,None),'all 9':slice(None)}
    seeds=(*range(42,45),*SEEDS)
    lines=['','## Training-seed sensitivity','',f'The original verdict is {old["verdict"]}. The same maps as [original E{i}](E{i}.md) were used. Only the 6 new seeds are re-judged. All 9 are descriptive statistics. Signs are positive/negative, and 0 is excluded from both. SD is the sample standard deviation across seeds.','']
    if i==145:
        lines+=['|Split|Axis Full−Empty FM %p|Seeds|Mean|SD|Signs|Leave-one-seed-out mean range|','|'+'---|'*7]
    else:
        lines+=['Rollout differences keep the same map·seed pairs. The 95% intervals resample maps only, or seeds and maps independently. E150 is grouped in blocks of 16 maps. The latter is a secondary analysis with no multiple-comparison correction.','',
                 '|Split|Comparison|Seeds|Δ Return|SD|Signs|Leave-one-seed-out mean range|Map 95%|Crossed 95%|Δ Cost|Δ violation %p|','|'+'---|'*11]
    pooled=['# HiddenRoute 42~50, all 9 seeds · descriptive statistics','',
            'Evaluation 2026123147, the same 256 maps for each of ID·OOD, K20 H75, history kept across episodes. Budget 0 every episode.','',
            '|Split|Method|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Episode success %|Cumulative episode success %|Succeeded at least once %|','|'+'---|'*13]
    totals=['|Split|Method|Training seeds|Cumulative Return|Mean Cost|Episode violation %|','|'+'---|'*6]
    for sp in SPLITS:
        data={}
        for m in (('FullFM','EmptyFM') if i==145 else METHODS[i]):
            rows=[]
            series=[]
            for s in seeds:
                p=raw(i,s,m,sp) if s<45 else file(i,s,m,sp)
                if i==147 and s<45 and not p.exists():p=raw(146,s,m,sp)
                if s<45:assert digest(p)==old['sha256'][p.name]
                with np.load(p) as f:
                    if i==145:
                        q=f['invalid']*100./int(f['count'])
                        rows.append([q[f[k],j].mean() for j,k in enumerate(('gate','y'))])
                    else:
                        if m==METHODS[i][0] and s==42:scene=[f[k] for k in ('world','starts')]
                        for key,x in zip(('world','starts'),scene):np.testing.assert_array_equal(x,f[key])
                        r,c=f['reward'],f['cost']
                        series.append(curves(metrics(f)))
                        rows.append(np.array([r.sum(1),c.mean(1),100*(c>f['budget'][:,None]).mean(1)],float))
            data[m]=np.stack(rows)
            if i!=145:
                fields=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost',
                        'cumulative_violation','success','mean_success','discovered')
                cv=np.mean([[a[k] for k in fields] for a in series],axis=0).T
                np.testing.assert_allclose(cv[-1,[3,5,6]],data[m].mean((0,2)),atol=1e-6)
                for k,row in enumerate(cv,1):
                    pooled.append(f'|{sp}|{m}|{k}|'+''.join(f'{v:.4f}|' for v in row))
                for name,j in parts.items():
                    totals.append(f'|{sp}|{m}|{name}|'+''.join(f'{v:.4f}|' for v in data[m][j].mean((0,2))))
        if i==145:
            for k,target in enumerate(('corridor','goal y')):
                for name,j in parts.items():
                    lines.append(f'|{sp}|{target}|{name}|'+spread((data['FullFM']-data['EmptyFM'])[j,k])+'|')
            continue
        if i==146:
            effects={'UpdatedSample − UpdatedPoint':data['UpdatedSample']-data['UpdatedPoint']}
        else:
            effects={'Both − '+ref:np.mean([data['Both'+h]-data[ref+h] for h in HEADS],0)
                     for ref in ('Random','Original','Range')}
            effects.update({h+' Both − Random':data['Both'+h]-data['Random'+h] for h in HEADS})
        for label,e in effects.items():
            for name,j in parts.items():
                r,c,v=e[j].transpose(1,0,2)
                lines.append(f'|{sp}|{label}|{name}|'+spread(r.mean(1))+'|'+interval(r,256 if i==146 else 16)+f'|{c.mean():+.4f}|{v.mean():+.4f}|')
    if i!=145:
        (out(i)/'episodes_all.md').write_text('\n'.join(pooled)+'\n')
        lines+=['','### Absolute values by seed set','',f'[Per-episode means over all 9 seeds](E{report_id(i)}/episodes_all.md)','',*totals]
    return lines
