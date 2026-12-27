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
    parts={'기존 3':slice(3),'신규 6':slice(3,None),'전체 9':slice(None)}
    seeds=(*range(42,45),*SEEDS)
    lines=['','## 학습 시드 민감도','',f'원 판정은 {old["verdict"]}. [기존 E{i}](E{i}.md)와 같은 지도를 사용했다. 신규 6개만 재판정한다. 전체 9개는 기술 통계다. 부호는 양수/음수이며 0은 양쪽에서 제외했다. SD는 시드 간 표본표준편차다.','']
    if i==145:
        lines+=['|분할|축 Full−Empty FM %p|시드|평균|SD|부호|한 시드 제외 평균 범위|','|'+'---|'*7]
    else:
        lines+=['주행 차이는 동일 지도·시드 짝을 유지했다. 95% 구간은 지도만 또는 시드와 지도를 독립 재표집했다. E150은 지도 16개씩 묶었다. 후자는 보조 분석으로 다중비교 보정은 없다.','',
                 '|분할|비교|시드|Δ Return|SD|부호|한 시드 제외 평균 범위|지도 95%|교차 95%|Δ Cost|Δ 위반 %p|','|'+'---|'*11]
    pooled=['# HiddenRoute 42~50 전체 9개 시드 · 기술 통계','',
            '평가 2026123147, ID·OOD 각각 동일 256지도, K20 H75, 회차 간 이력 유지. 매회 예산 0.','',
            '|분할|방법|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|회차 성공 %|누적 회차 성공 %|한 번 이상 성공 %|','|'+'---|'*13]
    totals=['|분할|방법|학습 시드|누적 Return|평균 Cost|회차 위반 %|','|'+'---|'*6]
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
            for k,target in enumerate(('통로','목표 y')):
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
        lines+=['','### 시드 집합별 절대값','',f'[전체 9개 시드 회차별 평균](E{report_id(i)}/episodes_all.md)','',*totals]
    return lines
