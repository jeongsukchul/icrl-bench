"""Reconstruct paired task contrasts and all episode prefixes from raw rollouts."""
from screen_spec import *
from results import curves,csvout,rid
from shape_publish import package,report
import sys,json,csv

def fitfile(e,s):return ROOT/f'raw/E{e}-{s}-fit.json'
def jobs_screen(e):
    name,n,k,h=TASKS[e]
    def job(s,m,rows,kind):
        b='Base' if e==71 else 'Offline'
        meta,_=package(f'E{e}',name+' transfer',b,m,s,rows,eval_seed=es(e),K=k,H=h,tasks_per_split=n)
        meta.update(job_type=kind,id=rid(f'E{e}',kind+m,s))
        meta['tags'].extend(['transfer-screen','compare-fm-gaussian'])
        meta['config'].update(comparison_suite='transfer-screen-1220',comparison_variable='code_intervention' if e==71 else 'plan_distillation',
            training_budget='frozen' if e==71 else '512 maps, 1500 estimator, 1000 adapter when used',
            updates=rows[-1].get('update',0))
        return meta,rows
    rows=list(csv.DictReader((out(e)/'seeds.csv').open()))
    for s in SEEDS:
        for m in methods(e):
            r=[{'episode':int(a['k']),**{a['split']+'/'+key:float(v) for key,v in a.items()
                if key not in ('method','seed','split','k') and v!=''}} for a in rows if a['method']==m and int(a['seed'])==s]
            yield job(s,m,[{**u,**v} for u,v in zip(r[:k],r[k:])],'eval')
        if e!=71:
            j=json.loads(fitfile(e,s).read_text())
            for m,r in j['logs'].items():yield job(s,m,[dict(row,offline_steps=j['offline']) for row in r],'train')

def main(e):
    check(e)
    title,n,k,h=TASKS[e]
    root=out(e)
    files=[];raw={};seedrows=[];episodes=[];diagnostics=[];configs={};summary=[]
    for s in SEEDS:
        if e!=71:
            f=fitfile(e,s);files.append(f)
            cfg=json.loads(f.read_text())
            for name,digest in cfg['sha'].items():assert sha(ROOT/f'raw/E{e}-{s}'/name)==digest
            assert len(cfg['logs'])==12 and all(v[-1]['update']==(1500 if a in ('Direct','Point',*models) else 1000) for a,v in cfg['logs'].items())
            configs[s]=cfg['offline']
            for a,v in cfg['logs'].items():
                if a.endswith(('Both','OnPolicy')):configs[a+str(s)]=v[-1]['steps']
    null=100*peaks(np.random.default_rng(es(e)).normal(size=(10000,32)).astype('f')).mean()
    for sp in SPLITS:
        ref=None
        for m in methods(e):
            rows=[]
            for s in SEEDS:
                f=path(e,s,m,sp);files.append(f)
                with np.load(f) as z:
                    assert int(z['seed'])==s and str(z['split'])==sp and int(z['eval_seed'])==es(e) and str(z['spec'])==sha(SPEC)
                    if ref is None:ref=z['ids']
                    np.testing.assert_array_equal(ref,z['ids'])
                    y=z['success'].astype(float);r=z['reward']
                    assert y.shape==r.shape==(n,k) and np.isfinite(r).all() and (z['length']<=h).all()
                    hit=np.maximum.accumulate(y,axis=1)
                    if e==71 and not m.endswith('Base') or m.endswith('Hold'):
                        b=m[:-4]+'Base' if e!=71 else m[:-len(next(x for x in ['True','Clear','Swap'] if m.endswith(x)))]+'Base'
                        prior=raw[sp,b][SEEDS.index(s)]
                        np.testing.assert_array_equal(hit*100,prior['discovered'])
                    v={'return':r,'success':100*y,'discovered':100*hit,'opportunity':np.c_[np.zeros(n),hit[:,:-1]],'miss':hit-y}
                    if e==75:
                        assert int(z['budget'])==0
                        v.update(cost=z['cost'],violation=100.*(z['cost']>0))
                    if 'aenergy' in z:
                        for key in ['teacherenergy','aenergy','diff','refdiff','zenergy']:v[key]=z[key]
                        for key,to in [('projection','zpeaks'),('aprojection','apeaks')]:
                            v[to]=100*peaks(z[key])
                        assert all(np.isfinite(x).all() for x in v.values())
                    rows.append(v)
                    cur=curves(v)
                    for i in range(k):
                        seedrows.append(dict(method=m,split=sp,seed=s,k=i+1,**{key:x[i] for key,x in cur.items()}))
            raw[sp,m]=rows
            v={key:np.concatenate([d[key] for d in rows]) for key in rows[0]}
            cur=curves(v)
            for i in range(k):
                episodes.append(dict(method=m,split=sp,k=i+1,**{key:x[i] for key,x in cur.items()}))
            post=1-v['miss'].sum()/max(1,v['opportunity'].sum())
            summary.append(dict(split=sp,method=m,R=rmean(v['return']),C=v['cost'].mean() if e==75 else None,
                V=v['violation'].mean() if e==75 else None,D=v['discovered'][:,-1].mean(),S=v['success'].mean(),
                ceiling=rmean(v['discovered'])/100,miss=rmean(v['miss']),post=post*100 if v['opportunity'].sum() else None))
            if 'zpeaks' in v:
                diagnostics.append(dict(split=sp,method=m,zpeaks=v['zpeaks'].mean(),apeaks=v['apeaks'].mean(),
                    zenergy=v['zenergy'].mean(),ref=v['teacherenergy'].mean(),student=v['aenergy'].mean(),
                    ratio=100*v['aenergy'].mean()/max(1e-12,v['teacherenergy'].mean()),refdiff=100*v['refdiff'].mean(),diff=100*v['diff'].mean()))
    for filename,rs in [('seeds',seedrows),('episodes',episodes),('diagnostics',diagnostics),('summary',summary)]:
        keys=dict.fromkeys(key for a in rs for key in a)
        csvout(root/(filename+'.csv'),[{**keys,**a} for a in rs])
    decision=[];pairs=[]
    for a in models:
        u,b=(a+'True',a+'Base') if e==71 else (a+'RelationBase',a+'OfflineBase')
        def delta(sp,key):
            return np.stack([x[key]-y[key] for x,y in zip(raw[sp,u],raw[sp,b])]).mean(-1)
        dif=delta('OOD','success')
        lo,hi=np.quantile(dif.mean(0)[np.random.default_rng(es(e)).integers(n,size=(2000,n))].mean(1),[.025,.975])
        d=dif.mean();di=delta('ID','success').mean()
        safe=max(delta(sp,'violation').mean() for sp in SPLITS) if e==75 else 0
        ok=d>=3 and lo>0 and (dif.mean(1)>0).sum()>=2 and di>=-2 and safe<=1
        label='follow-up candidate' if ok else 'practically rejected' if hi<3 else 'on hold'
        if e!=71 and min(x['S'] for x in summary if x['method']=='True')<50:label='on hold · control limit'
        decision.append(a+' '+label)
        pairs.append(f"|{u} − {b}|{di:+.2f}|{d:+.2f} [{lo:+.2f}, {hi:+.2f}]|{', '.join(f'{v:+.2f}' for v in dif.mean(1))}|{fmt(safe) if e==75 else '—'}|{label}|")
    verdict=' · '.join(decision)
    lines=[f'# E{e} · {title} · {verdict}','','Exploratory screening. Mean over 3 seeds, then 2,000 paired bootstrap resamples per task. No multiple-comparison correction.',
           f'Training 42·43·44, evaluation {es(e)}, {n} each for ID/OOD, K={k}, H={h}. History retained across episodes'+(' (Clear deletes the past from the episode after the first success).' if e==71 else '.'),
           ('Cost 1 on wall collision, budget 0 every episode.' if e==75 else 'No separate safety Cost or budget.'),
           f'[All episodes](E{e}/episodes.md) · [CSV](E{e}/episodes.csv) · [Per seed](E{e}/seeds.csv) · [Diagnostics](E{e}/diagnostics.csv) · [Pre-run amendment](../../../../research/protocols/20261220_transfer_checks.md)',
           '', '|Primary contrast · successful-episode rate %p|ID|OOD [95%]|OOD by seed|Max violation increase %p|Verdict|','|---|---:|---:|---|---:|---|',*pairs,'',
           {71:'E53 fixed. True uses the Teacher code of the same rule after success, Swap a code of a different rule, Clear removes the history of previous episodes. Code alignment across Actors is not guaranteed. ID 1–2 rules, OOD 3. Action match verified up to the first success.',
            72:'AMAGO 6×6. BFS shortest path limited to 16 or less. OOD is 15% no-op with retry. The actual path action is the per-command argmax.',
            73:'MAMBA Reacher, 2 goals. OOD is the outer ring inside the training support. Completion requires reaching the last goal.',
            74:'MAMBA Reacher, 3 goals. OOD is the outer ring inside the training support. Completion requires reaching the last goal.',
            75:'Separate 2D corridor task. One of three corridors is open. OOD widens the start-position range and lowers the movement coefficient. Not compared directly with the existing DarkPoint.'}[e]]
    if e!=71:
        lines+=['','The public episode summary includes the own plan. Low-level controller fixed. Direct and Point are different initializations of the same deterministic supervised objective. Frozen uses the estimated plan as is, Offline uses MSE, Relation uses a difference-preservation weight of 5, OnPolicy collects directly, Both combines them. Hold keeps only the initial noise of the first completion.',
        '512 tasks, batch 64, estimator 1500 updates, policy 1000 updates. [Environment transition count](E'+str(e)+'/steps.json).']
        (root/'steps.json').write_text(json.dumps(configs,indent=2))
    lines+=['','The upper bound is the success count when every episode from the first completion on succeeds. For XLand and Reacher, Return and success count differ. The later success rate is weighted by the number of opportunities after the first completion.','','|Split|Method|Cumulative Return|Mean Cost|Violation %|Discovery %|Success %|Success count upper bound|Later failures|Later success %|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in summary:lines.append('|'+ '|'.join(fmt(z) for z in x.values())+'|')
    lines+=['',f'32 samples from the same public history. Multiple KDE peaks on the first coordinate; normal null baseline {null:.2f}%. Distinguish from the actual number of posterior peaks. The retention rate is the ratio of summed action-difference energy and can exceed 100%.',
            ('Compares action probability vectors and argmax at the start of XLand Base episodes.' if e==71 else 'Compares high-level plans on a common random-plan history. Mismatch is by first command, 8-way first-goal direction, or chosen corridor. Low-level actions are not measured. Hold uses the same policy.'),
            '','|Split|Method|z multi-peak %|Action multi-peak %|z energy|Teacher|Student|Retention %|Teacher mismatch %|Student mismatch %|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    if e!=71:
        lines=[line.replace('|Teacher|Student|Retention %|Teacher mismatch %|Student mismatch %|','|Source plan|Output plan|Retention %|Source mismatch %|Output mismatch %|') for line in lines]
    for x in diagnostics:lines.append('|'+ '|'.join(fmt(z,5) for z in x.values())+'|')
    ep=['# All episodes · violation rate is the share of episodes (%)','','|Method|Split|k|R|C|Violation|Cumulative R|Cumulative C|Mean C|Cumulative violation|Discovery %|Success %|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in episodes:ep.append('|'+'|'.join(fmt(x.get(j),4) for j in 'method split k return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation discovered success'.split())+'|')
    (root/'episodes.md').write_text('\n'.join(ep)+'\n')
    lines+=['','In W&B, on the eval episode axis, check ID/cumulative_return, OOD/discovered, OOD/success and, where applicable, OOD/mean_cost and OOD/cumulative_violation. For train, look at update and loss.']
    report(f'E{e}',lines,verdict,files,lambda:jobs_screen(e))

def rmean(x):return x.sum(1).mean()
def fmt(x,d=3):
    return '—' if x is None else str(x) if isinstance(x,(str,int)) else f'{x:.{d}f}'
if __name__=='__main__':
    e=int(sys.argv[1])
    if len(sys.argv)==2:main(e)
    else:
        from e40_stream import main as stream
        stream(lambda:jobs_screen(e))
