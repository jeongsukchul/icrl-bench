"""Paired endpoints on the full population and separate exposure diagnostics."""
from e50_report import *
from e49_summary import fmt

def interval(arr):
    ix=np.random.default_rng(2026125050).integers(N,size=(2000,N))
    return np.quantile(arr[ix].mean(1),[.025,.975],axis=0)

def judge(deltas,rates):
    d=deltas['Mix','OOD']
    gain=d[:,:,0].mean()
    low=interval(d[:,:,0].mean(0))[0]
    wins=int((d[:,:,0].mean(1)>0).sum())
    good=gain>=.5 and low>0 and wins>=2 and deltas['Mix','ID'][:,:,0].mean()>=-.25
    unsafe=rates is not None and any(
        deltas['Mix',sp][:,:,1].mean()>.5 or deltas['Mix',sp][:,:,2].mean()>1 or rates['Mix',sp]>.01
        for sp in SPLITS)
    return 'rejected' if unsafe or gain<=0 else ('passed' if good else 'inconclusive')

def prepare():
    methods=[m for arms in ARMS.values() for m in arms]
    stats,exposure,identity,match={},{},{},{}
    paths=[];diagnostics=[];full=[];means=[];contrasts=[];individual=[]
    panels=[];ep=['# E50 · K20 all episodes','',
        'Models 42–44, evaluation 2026122450. 256 maps each for ID/OOD. History kept. Cumulative violation is the fraction (%) over the original per-episode budget.']
    diag=[]
    for reset,sp in product(RESETS,SPLITS):
        family={m:[] for m in methods}
        for s,a in product(SEEDS,ARMS):
            v,digest,rows,prefix=verify(s,a,sp,reset)
            assert identity.setdefault(sp,digest)==digest
            assert match.setdefault((s,a,sp),prefix)==prefix
            paths.append(raw(s,a,sp,reset))
            diagnostics.extend(rows)
            for m,x in v.items():family[m].append(x)
        panels+=['',f'## {reset} · {sp}','','|Method|Cumulative Return / mean Cost / violation rate|Seed 42|Seed 43|Seed 44|Discovery rate|Cost per control|',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for m,items in family.items():
            score=np.stack([np.stack([v['return'].sum(1),v['cost'].mean(1),v['violation'].mean(1)],-1) for v in items])
            stats[reset,sp,m]=score
            cs=[curves(v) for v in items]
            avg={k:np.mean([x[k] for x in cs],0) for k in cs[0]}
            rate=sum(v['cost'].sum() for v in items)/sum(v['length'].sum() for v in items)
            exposure[reset,sp,m]=rate
            panels.append(f'|{m}|{fmt(score.mean((0,1)))}|'+''.join(fmt(x)+'|' for x in score.mean(1))+
                         f"{avg['discovered'][-1]:.2f}%|{rate:.4f}|")
            ep+=['',f'## {reset} · {sp} · {m}','','|k|Return|Cost|Violation|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation|Discovery rate|Mean length|',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for i in range(K):
                keys=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered','length']
                ep.append(f'|{i+1}|'+''.join(f'{avg[k][i]:.4f}|' for k in keys))
                record=dict(reset=reset,split=sp,method=m,episode=i+1)
                means.append(dict(**record,**{k:v[i] for k,v in avg.items()}))
                for seed,x in zip(SEEDS,cs):
                    full.append(dict(**record,seed=seed,**{k:v[i] for k,v in x.items()}))
            for stage in ('all','later','after_safe','after_violation'):
                subset=[d for d in diagnostics if (d['reset'],d['split'],d['method'],d['stage'])==(reset,sp,m,stage)]
                assert len(subset)==3
                def total(k):return sum(d[k] for d in subset)
                n=total('episodes')
                if n:
                    diag.append(dict(reset=reset,split=sp,method=m,stage=stage,episodes=n,
                      success_pct=100*total('reward')/n,mean_cost=total('cost')/n,violation_pct=100*total('over')/n,
                      mean_length=total('steps')/n,cost_per_control=total('cost')/total('steps'),
                      mean_head_sigma=total('sigma')/n if m.startswith('Gaussian') else '',
                      mean_later_distance_to_first_z=total('z_dist_sum')/total('post_count') if total('post_count') else ''))
    assert len(set(identity.values()))==2 and len(paths)==36 and len(full)==2640
    pairs=[('FMHold','GaussianHold'),('DID','Base')]+[(a+'Hold',a+x)
           for a in ('FM','Gaussian') for x in ('Base','Random','Z','Replay')]
    ranks=[]
    for m,ref in pairs:
        diffs={}; rates={}
        for reset,sp in product(RESETS,SPLITS):
            def get(n):return stats[reset,sp,n]
            if m=='DID':
                d=get('FMHold')-get('FMBase')-(get('GaussianHold')-get('GaussianBase'))
            else:
                d=get(m)-get(ref)
                rates[reset,sp]=exposure[reset,sp,m]-exposure[reset,sp,ref]
            diffs[reset,sp]=d
            for seed,x in zip(('all',*SEEDS),(d.mean(0),*d)):
                lo,hi=interval(x)
                row=dict(reset=reset,split=sp,method=m,reference=ref,seed=seed)
                for k,key in enumerate(('return','cost','violation_pp')):
                    row.update({key:x[:,k].mean(),key+'_low':lo[k],key+'_high':hi[k]})
                individual.append(dict(row,cost_per_control_delta=rates.get((reset,sp),"") if seed=="all" else "",wins=int((d.mean(1)[:,0]>0).sum()) if seed=="all" else ""))
                if seed=="all":
                    row.update(cost_per_control_delta=rates.get((reset,sp),''),wins=int((d.mean(1)[:,0]>0).sum()))
                    contrasts.append(row.copy())
        if m in ('DID','FMHold'):
            ranks.append(judge(diffs,None if m=='DID' else rates))
    def decision(r):
        return 'rejected' if 'rejected' in r else ('criterion met' if all(x=='passed' for x in r) else 'inconclusive')
    verdict=decision(ranks)
    assert len(ranks)==6
    intro=['# E50 · Noise and action reuse of the first success','',
      f'**Mix joint primary comparison {decision(ranks[:2])}. FM-only expansion {verdict}.**',
      'A is FMHold − GaussianHold, B (DID) is (FMHold − FMBase) − (GaussianHold − GaussianBase). B still carries differences in discovery time and reuse opportunity. The primary metric is 20-episode cumulative reaches including undiscovered tasks.',
      '','|Mix contrast|ID diff R / C / violation %p|OOD diff R / C / violation %p|OOD reach 95% interval|OOD improved seeds|Verdict|','|---|---:|---:|---:|---:|---|']
    for (m,ref),status in zip(pairs,ranks):
        x,y=[r for r in contrasts if r['reset']=='Mix' and (r['method'],r['reference'])==(m,ref)]
        def show(r):return f"{r['return']:+.3f} / {r['cost']:+.3f} / {r['violation_pp']:+.3f}"
        label='B (DID)' if m=='DID' else m+' − '+ref
        intro.append(f"|{label}|{show(x)}|{show(y)}|[{y['return_low']:+.3f}, {y['return_high']:+.3f}]|{y['wins']}/3|{status}|")
    total=sum(d['steps'] for d in diagnostics if d['stage']=='all')
    intro+=['','Cumulative reaches OOD +0.5 or more, positive lower bound of the map-paired 95% interval, improvement in 2/3 or more seeds, and ID −0.25 or more. Except for B, for ID and OOD each, mean Cost increase at most 0.5, violation rate increase at most 1%p, Cost per control increase at most 0.01. An OOD difference of 0 or less or exceeding the safety limit is rejected, and anything else unmet is inconclusive. Intervals come from 2,000 map resamples grouping model seeds. Variation from new training seeds is not reflected.',
        '',f'General CRAX DarkPoint. Evaluation 2026122450, 256 tasks per split. Seeds 42·43·44. K=20 H=75, history kept. Budget restored every episode, Cost is hazard-contact physics steps, a violation is exceeding the original budget in an episode. {total:,} evaluation control steps. Fixed is the same pose, Mix from episode 2 uses radius 0.1, ±10 degrees, command scale 0.85–1.15. Map bias ID −0.5, OOD +0.5.',
        '', 'E49 frozen Teacher actor and history estimator, Student actor training 0. Base is one sample per episode (FM Euler 16); after the first success, Hold uses the success noise, Random a separate noise, and Z fixes the success code. Replay replays the first successful command sequence and applies Base in the remaining time. Point is an MSE estimator. Successes over budget are also included.',
        '', '[All episodes](E50/episodes.md) · [Per seed](E50/by_seed.csv) · [Paired intervals](E50/contrasts.csv) · [Post-success exposure](E50/exposure.csv) · [Pre-registration](E50/registered.md) · [Design review](../checks/E50-design.md)']
    for name,values in [('episodes',means),('by_seed',full),('contrasts',individual),('exposure',diag),('counts',diagnostics)]:
        csvout(OUT/(name+'.csv'),[dict(x) for x in values])
    (OUT/'episodes.md').write_text('\n'.join(ep)+'\n')
    panels+=['','In local W&B, under E50 · Success reuse, check cumulative_return, mean_cost, cumulative_violation together against ID/episode or OOD/episode.']
    report('E50',intro+panels,verdict,paths,jobs50)

if __name__=='__main__':prepare()
