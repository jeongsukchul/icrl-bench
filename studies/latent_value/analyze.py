"""Paired task contrasts. The selector never sees the realized outcome."""
import csv,json,sys
import numpy as np
from paths import HERE,ROOT,I,SEEDS,SPLITS,ES,raw,sha,read

YES,NO,WAIT='supported','rejected','on hold'

def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def interval(x,alchemy=False):
    rng=np.random.default_rng(20261218)
    def w(n):return rng.multinomial(n,np.full(n,1/n),5000)/n
    avg=x.mean(0)
    if alchemy:
        rep=w(32)@avg.reshape(32,48)
        dist=(rep*w(48)).sum(1)
        cluster=np.quantile(rep.mean(1),[.025,.975])
    else:
        dist=w(256)@avg
        cluster=['NA','NA']
    return *np.quantile(dist,[.025,.975]),*cluster

def aggregate(exp):
    folder=ROOT/'reports'/exp
    folder.mkdir(exist_ok=True)
    output=[];diff=[];extra=[];files={}; verdict={}
    def load(path):
        files[path.name]=sha(path)
        return dict(np.load(path,allow_pickle=False))
    def contrast(split,arm,base,metric,x):
        lo,hi,cl,ch=interval(x,exp=='E17')
        d=x.mean(-1)
        row=dict(split=split,arm=arm,baseline=base,metric=metric,delta=x.mean(),low=lo,high=hi,
                 repeat_low=cl,repeat_high=ch,**{f's{s}':v for s,v in zip(SEEDS[exp],d)})
        diff.append(row)
        return row
    def curves(sp,label,d,start=1):
        for seed in [*SEEDS[exp],'mean']:
            for k in range(next(iter(d.values())).shape[-1]):
                row=dict(split=sp,method=label,seed=seed,k=k+start)
                for name,v in d.items():
                    a=v[...,k] if seed=='mean' else v[seed-42,...,k]
                    row[name]=np.nanmean(a)
                output.append(row)
    if exp=='E09':
        primary=[]
        for sp in SPLITS:
            stats=[]
            for s in SEEDS[exp]:
                f=raw(exp,s,sp)
                z=load(f); v=load(raw(exp,s,sp,'scores'))
                assert v['source']==sha(HERE/'controls.py') and v['input_sha']==sha(f)
                assert z['source']==sha(HERE/'direction.py') and z['checks'].max()<.01
                assert np.isfinite(v['values']).all() and v['values'][...,4].max()<1.e-7
                stats.append(v['values'])
            for j,name in enumerate(['gaussian','fm']):
                a=np.stack(stats)[:,j]
                original=a[:,0,...,0]
                for method,b in zip(v['arms'],[a[:,:1],a[:,1:9],a[:,9:17],a[:,17:]]):
                    label=name+'_'+method
                    mask=b[...,1].astype(bool)
                    # Average over interventions and history sources for each task and episode.
                    def avg(u):return u.mean((1,2))
                    def valid(u):
                        count=avg(mask)
                        return np.divide(avg(u*mask),count,out=np.full_like(count,np.nan),where=count>0)
                    mse=valid(b[...,0])
                    displacement=avg(b[...,2])
                    sens=np.divide(avg(b[...,5]),displacement,out=np.zeros_like(displacement),where=displacement>0)
                    curves(sp,label,dict(action_mse=mse,valid_pct=100*avg(mask),squared_displacement=displacement,
                               rejection_pct=100*avg(b[...,3]),action_change_per_sq_displacement=sens),16)
                    if method=='original':continue
                    paired=valid(original[:,None]-b[...,0])
                    assert np.isfinite(paired).any(axis=-1).all() or method=='donor'
                    if method=='donor':
                        extra.append(dict(split=sp,method=label,accepted_pct=mask.mean()*100,
                              matched_original_minus_donor=(original[:,None]-b[...,0])[mask].mean()))
                        continue
                    d=contrast(sp,name+'_original',label,'action_mse',paired.mean(-1))
                    if name=='fm':primary.append((sp,d,mask.mean()))
        good=all(valid>=.9 for _,_,valid in primary)
        tests=[d for sp,d,_ in primary if sp=='OOD']
        support=all(d['delta']>.01 and d['low']>0 and sum(d['s'+str(s)]>0 for s in SEEDS[exp])>=4 for d in tests)
        reject=all(d['low']>=-.01 and d['high']<=.01 for d in tests) or all(d['high']<0 for d in tests)
        verdict['FM']=WAIT if not good else YES if support and all(d['delta']>0 for _,d,_ in primary) else NO if reject else WAIT
    elif exp=='E17':
        main=[]
        for sp in SPLITS:
            all_v=[]
            for s in SEEDS[exp]:
                f=raw(exp,s,sp)
                z=load(f); g=load(raw(exp,s,sp,'dp'))
                log=raw(exp,s,'logits')
                files[log.name]=sha(log)
                assert g['input_sha']==sha(f) and g['source']==sha(HERE/'decision.py') and g['logits']==files[log.name]
                assert np.isfinite(g['q']).all() and np.all((g['prob']>=0)&(g['prob']<=1))
                a,b=z['r']
                np.testing.assert_array_equal(a[:,:5],b[:,:5])
                p=g['prob']
                methods=list(g['methods'])
                scores=g['scores']
                v=a+p[...,None]*(b-a)
                all_v.append(v)
                for j,m in enumerate(methods):
                    extra.append(dict(split=sp,method=m,seed=s,disagree_pct=100*g['disagree'].mean(),
                          switched_and_disagree_pct=100*(p[j]*g['disagree']).mean(),
                          overlap_reward_pct=400*np.minimum(p[j],p[4]).mean(),cutoff_ties=int(g['ties'][j-4]) if j>=4 else 'NA',
                          predicted_optimal_gain=(scores[-2]*p[j]).mean(),predicted_policy_gain=(scores[-1]*p[j]).mean(),
                          realized_gain=(v[j]-a).sum(-1).mean()))
            v=np.stack(all_v)
            for i,m in enumerate(methods):
                curves(sp,m,{'return':v[:,i],'cumulative_return':v[:,i].cumsum(-1)})
            for arm,base in [('qstar25',x) for x in methods if x!='qstar25']+[('qpi25','reward25'),('info25','reward25')]:
                x=v[:,methods.index(arm)]-v[:,methods.index(base)]
                for metric,y in [('total',x.sum(-1)),('ep6',x[...,5]),('late',x[...,6:].sum(-1))]:
                    d=contrast(sp,arm,base,metric,y)
                    if arm=='qstar25' and base in ['reward25','disagree25'] and metric=='total':main.append(d)
        support=all((d['low']>0 and min(d['s42'],d['s43'],d['s44'])>0) if d['split']=='OOD' else d['delta']>=0 for d in main)
        reject=any(d['high']<0 and max(d['s42'],d['s43'],d['s44'])<0 for d in main if d['split']=='OOD')
        verdict['Q*']=YES if support else NO if reject else WAIT
    elif exp=='E18':
        from handoff_stats import evaluate
        verdict=evaluate(load,curves,contrast,extra)
    elif exp=='E10':
        from student_stats import evaluate
        verdict=evaluate(load,curves,contrast,extra)
    else:raise ValueError(exp)
    assert all(np.isfinite(v) for row in output for v in row.values() if not isinstance(v,str))
    write_csv(folder/'curves.csv',output)
    write_csv(folder/'contrasts.csv',diff)
    write_csv(folder/'checks.csv',extra)
    if exp=='E18':
        for name in ('contrasts.csv','checks.csv'):
            assert (folder/name).stat().st_size > 0
    (folder/'verified.json').write_text(json.dumps(dict(verdict=verdict,files=files,
        eval_seed=ES[exp],seeds=list(SEEDS[exp]),analysis=sha(__file__),curves=sha(folder/'curves.csv')),ensure_ascii=False,indent=2))
    print(exp,verdict)
if __name__=='__main__':
    for e in sys.argv[1:]:aggregate(e)
