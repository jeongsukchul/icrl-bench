"""Crossed bootstrap for E162-163, rule (not repetition) is the task cluster."""
import sys,json
import numpy as np
from event_spec import *
from shape_publish import report

def table(names):
    return ['|'+names+'|','|'+'---|'*(1+names.count('|'))]
def row(*v):return '|'+ '|'.join(f'{x:.5f}' if isinstance(x,(float,np.floating)) else str(x) for x in v)+'|'
def pooled(data):
    mean=lambda names:np.mean([data[k] for k in names],axis=0)
    for rule in RULES:
        data[rule]=mean([label(m,n,rule) for m,n in product(SOURCES,NS)])
    for group,models in [('Prior',SOURCES[:2]),('Learned',SOURCES[2:])]:
        data[group]=mean([label(m,n,'SumNLL') for m,n in product(models,NS)])
    for n in NS:
        for r in RULES:data[r+str(n)]=mean([label(m,n,r) for m in SOURCES])
def compare(i,values):
    b=48 if i==162 else 256
    rng=np.random.default_rng(ES[i]+2000)
    sw=rng.multinomial(3,[1/3]*3,8000)/3
    mw=rng.multinomial(b,[1/b]*b,8000)/b
    w=(sw[:,:,None]*mw[:,None,:]).reshape(8000,-1)
    comparisons=[('SumNLL','MaxNLL'),('Learned','Prior'),('SumNLL','AllMax'),('MaxNLL','MinMax')]
    for n in NS:
        comparisons.append((f'SumNLL{n}',f'MaxNLL{n}'))
        for m in SOURCES:
            for r in ('MaxNLL','AllMax','MinMax'):
                comparisons.append((label(m,n,'SumNLL'),label(m,n,r)))
    for direct in DIRECT:
        comparisons.extend((k,direct) for k in (*RULES,*METHODS[:-2]))
    lines=table('Split|Comparison|ΔCumulative Return|98.75% interval|Seeds 42·43·44')
    decision=[]
    for sp,d in values.items():
        names=list(d)
        x=np.stack([d[m][:,:,-1,2] for m in names],-1)
        if i==162:x=x.reshape(3,32,b,-1).mean(1)
        dist=w@x.reshape(3*b,-1)
        for ix,(a,c) in enumerate(comparisons):
            j,k=names.index(a),names.index(c)
            seeds=(x[:,:,j]-x[:,:,k]).mean(1)
            avg=seeds.mean()
            lo,hi=np.quantile(dist[:,j]-dist[:,k],[.00625,.99375])
            lines.append(row(sp,a+' − '+c,avg,f'[{lo:+.5f}, {hi:+.5f}]',', '.join(f'{s:+.5f}' for s in seeds)))
            if ix<2 and sp=='OOD':
                margin=TASKS[ENV[i]][-1]
                verdict='support candidate' if avg>=margin and lo>0 and min(seeds)>0 else 'practical-advantage expansion stopped' if hi<margin else 'on hold'
                decision.append(f'{"AB"[ix]} {a} − {c} {avg:+.4f} [{lo:+.4f}, {hi:+.4f}] · positive {sum(seeds>0)}/3 · {verdict}')
    return lines,decision
def build(i):
    guard(i)
    folder=out(i)
    env,b,k,h=TASKS[ENV[i]][:4]
    meta=f'Evaluation {ES[i]}, training 42·43·44. {b} each for ID and OOD. K={k}, H={2 if i==162 else h}. History kept across episodes. Cost, budget and violation rate not applicable.'
    jobs=[]; files=[]; common={}; allvals={sp:{} for sp in SPLITS}
    for s in SEEDS:
        d=folder/f's{s}'
        entries=json.loads((d/'entries.json').read_text())
        assert len(entries)==43
        jobs.extend(entries)
        with np.load(d/'metrics.npz') as f:
            for sp in SPLITS:
                for key in ('world','order' if i==162 else 'keys'):
                    val=f[sp+key]
                    np.testing.assert_array_equal(common.setdefault(sp+key,val),val)
                if i==162:np.testing.assert_array_equal(f[sp+'world'],np.tile(np.arange(48),32))
                for m in METHODS:
                    path=raw(i,s,m,sp)
                    assert digest(path)==path.with_suffix('.sha').read_text()
                    files.append(path)
                    v=f[sp+m]
                    assert np.isfinite(v).all() and v.shape==(b,k,5)
                    np.testing.assert_allclose(v[...,2],v[...,0].cumsum(1))
                    allvals[sp].setdefault(m,[]).append(v)
    assert len(files)==252 and len(jobs)==129
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    by_method={(m['config']['seed'],m['config']['method']):r for m,r in jobs}
    cols='Cumulative Return|Episode success %|Succeeded at least once %'
    tab=table('Split|Method|'+cols)
    seeds=table('Split|Method|Seed|'+cols)
    episodes=table('Split|Method|Seed|k|Episode Return|Episode success %|'+cols)
    diagnostics=table('Split|Method|Mean unique candidates|MaxNLL·SumNLL disagreement %|MinMax tie %|MaxNLL tie %|SumNLL tie %|Trained code distance|NLL per transition of chosen code'+('|Answer included %|Compatible candidate exists %|Compatible chosen %|Compatible rule count' if i==162 else ''))
    summary=table('Split|Method|'+cols)
    def avg(sp,m,key):
        return np.mean([r[sp+'/'+key] for s in SEEDS for r in by_method[s,m][1:]])
    for sp,v in allvals.items():
        for m in list(v):v[m]=np.stack(v[m])
        pooled(v)
        for m,arr in v.items():
            x=arr.mean(1)
            tab.append(row(sp,m,*x.mean(0)[-1,2:]))
            if m in (*RULES,'Prior','Learned',*DIRECT):
                summary.append(tab[-1])
            for s,a in zip((*SEEDS,'mean'),[*x,x.mean(0)]):
                seeds.append(row(sp,m,s,*a[-1,2:]))
                episodes.extend(row(sp,m,s,t+1,*r) for t,r in enumerate(a))
            if m in METHODS and m not in DIRECT:
                values=[avg(sp,m,'unique')]+[100*avg(sp,m,j) for j in ('max_sum_change','minmax_tie','maxnll_tie','sumnll_tie')]
                values.extend(avg(sp,m,j) for j in ('ref_distance','nll_per_event'))
                if i==162:
                    values.extend(100*avg(sp,m,j) for j in ('true_in_pool','consistent_in_pool','consistent_choice'))
                    values.append(avg(sp,m,'consistent_rules'))
                diagnostics.append(row(sp,m,*values))
    diffs,decision=compare(i,allvals)
    val=table('Seed|Validation NLL|Shuffled-code NLL|Positive %')
    gaps=[]
    for s in SEEDS:
        a=by_method[s,'EventFit'][-1]
        gaps.append(a['valid/shuffled_nll']-a['valid/nll'])
        val.append(row(s,a['valid/nll'],a['valid/shuffled_nll'],100*a['valid/hit_rate']))
    disagree=np.mean([avg('OOD',label(m,n,'AllMax'),'max_sum_change') for m,n in product(SOURCES,NS)])
    gate=f'Seeds where the true-code NLL is lower on held-out histories {sum(x>0 for x in gaps)}/3. On the same candidates of OOD AllMax episodes 2~{k}, MaxNLL and SumNLL chosen-code disagreement {100*disagree:.3f}%. '+('Minimum condition for mechanism interpretation passed.' if min(gaps)>0 and disagree>=.05 else 'Mechanism not identified. The performance verdict is kept.')
    spec=('32 orders for each of the 48 rules, OOD is grouped by axis. One potion choice and one submission per episode. Outcome and reward count as one category. Every proposal was projected to the nearest signed permutation. Answer inclusion and history compatibility are post-hoc enumerations.' if i==162 else
          'Evaluated with new initial layouts on the existing ID and OOD rules. The conditional NLL of the success of each transition and, for a failed manipulation with a next view, of whether it changed, were added. The combination of the public goal and trained rules can differ from the actual generator. Trained proposals are continuous codes. The number of unique codes was approximated with fixed projection values.')
    desc=f'Equal weight for each distribution and N. Prior is the SumNLL mean of Uniform·TrainPrior, Learned that of Gaussian·GMM4·FM. Only A·B OOD are primary contrasts. With practical threshold +{TASKS[ENV[i]][-1]}, a positive interval lower bound and 3 positive seeds it is a support candidate, with the upper bound below the threshold expansion is stopped, and everything else is on hold. Intervals come from 8,000 paired resamples of seeds and rules. With 3 seeds, generalization is limited.'
    for name,rows in [('episodes',episodes),('seeds',seeds),('deltas',diffs),('diagnostics',diagnostics),('summary',tab)]:
        (folder/(name+'.md')).write_text('\n'.join([f'# E{i} · {env} · {name}','',meta,spec,desc,'',*rows])+'\n')
    links=' · '.join(f'[{title}](E{i}/{file}.md)' for file,title in [('episodes','All episodes'),('seeds','Seeds'),('deltas','Paired comparison'),('diagnostics','Candidate diagnostics'),('summary','Overall mean')])
    lines=[f'# E{i} · {env} observation accumulation and max single NLL','',*decision,'',meta,spec,desc,'',gate,'',links,'',*summary,'',
           '## Main differences','',*diffs[:8],*diffs[2+(len(diffs)-2)//2:8+(len(diffs)-2)//2],'',
           '## Event predictor validation','',*val,'','48 validation histories, mean per transition. Positive is +15 in Alchemy and positive reward in XLand. Candidate diagnostics such as ties and disagreement exclude empty histories. Control histories can differ after a rule branch.',
           'In W&B, group by job_type=eval, config.method and look at cumulative_return, mean_success, discovered on ID/episode, OOD/episode. EventFit uses train/updates and train/nll.','',
           '## All conditions','',*tab]
    report(f'E{i}',lines,' · '.join(decision),files,lambda:jobs)
if __name__=='__main__':build(int(sys.argv[1]))
