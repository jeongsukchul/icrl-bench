"""Paired preregistered decisions and complete adaptation curves."""
from reuse_report import *

def assess(e,delta,sparse):
    j=1 if e=='E51' else 0
    u=delta['OOD'][:,:,j]
    gain=u.mean()
    floor=delta['ID'][:,:,j].mean()
    lo=ci(e,u.mean(0))[0]
    wins=(u.mean(1)>0).sum()
    if sparse:return 'inconclusive (sparse)'
    if gain<=0 or floor<(-.25 if j else -1):return 'rejected'
    dense_ok=not j or all(x[:,:,0].mean()>=0 for x in delta.values())
    return 'passed' if dense_ok and gain>=(.5 if j else 1) and lo>0 and wins>=2 else 'inconclusive'

def ci(e,x):
    if e=='E52':x=x.reshape(32,48,*x.shape[1:]).mean(1)
    idx=np.random.default_rng(ES[e]+71).integers(len(x),size=(2000,len(x)))
    return np.quantile(x[idx].mean(1),[.025,.975],axis=0)

def verify_design(e):
    total=0
    for case,s in product(CONDITIONS[e],SEEDS):
        a,b=[checked(e,s,sp,case) for sp in SPLITS]
        total+=a[-1]+b[-1]
        eq(a[3],b[3])
        for sp,values in zip(SPLITS,(a,b)):
            base=checked(e,42,sp,case)
            eq(values[2],base[2])
            if e=='E52':eq(values[3],base[3])
            else:
                other=checked(e,s,sp,'Jitter')
                eq(other[3],values[3])
                eq(other[2][:,0],values[2][:,0])
                eq(other[0][:,:,0],values[0][:,:,0])
        if e=='E51':
            eq(a[2][:,:,:3],b[2][:,:,:3])
            eq(a[2][:,:,4:],b[2][:,:,4:])
        else:
            eq(np.sort(a[2]),np.sort(b[2]))
            assert (np.diff(b[2],axis=1)!=0).sum()==64
            for i in (0,3,6):eq(np.sort(a[2][:,i:i+3]),np.tile(np.arange(3),(32,1)))
    return total

def prepare(e):
    n,k,h=DIM[e]
    push=e=='E51'
    total=verify_design(e)
    data={}
    sparse={}
    paths=[]
    full=[]
    means=[]
    panels=[]
    contrasts=[]
    summary=[]
    status=[]
    setup=f'Evaluation {ES[e]}, models 42·43·44, {n:,} tasks per split, K={k} H={h}, history kept across episodes. Cost·budget·violation rate not defined. 0 new updates.'
    ep=[f'# {e} · all episodes','',setup,'','Success rate, cumulative mean success rate, and the share of tasks that succeeded at least once are in %.']
    for case,sp in product(CONDITIONS[e],SPLITS):
        panels+=['',f'## {case} · {sp}','','|Method|Cumulative Return|Successes / 10|Discovery rate %|Seed 42 Return|43|44|','|---|---:|---:|---:|---:|---:|---:|']
        paths.extend(raw(e,s,sp,case) for s in SEEDS)
        r,y=(np.stack([checked(e,s,sp,case)[i] for s in SEEDS]) for i in [0,1])
        for i,m in enumerate(arms(e)):
            sparse[case,sp,m]=int(y[:,i,:,:-1].any((0,2)).sum())
            data[case,sp,m]=np.stack([r[:,i].sum(-1),y[:,i].sum(-1)],-1)
            stats=metrics(r[:,i].reshape(-1,k),y[:,i].reshape(-1,k))
            panels.append(f"|{m}|{stats['cumulative_return'][-1]:.3f}|{stats['cumulative_success'][-1]:.3f}|{stats['discovered'][-1]:.2f}|"+'|'.join(f'{z:.3f}' for z in r[:,i].sum(-1).mean(-1))+'|')
            ep+=['',f'## {case} · {sp} · {m}','','|k|Return|Success rate|Cumulative Return|Cumulative successes|Cumulative mean success rate|Discovery rate|','|---|---:|---:|---:|---:|---:|---:|']
            v=[metrics(rr,yy) for rr,yy in zip(r[:,i],y[:,i])]
            for t in range(k):
                record=dict(condition=case,split=sp,method=m,episode=t+1)
                means.append(dict(record,**{a:x[t] for a,x in stats.items()}))
                full.extend(dict(record,seed=s,**{a:x[t] for a,x in values.items()}) for s,values in zip(SEEDS,v))
                ep.append(f'|{t+1}|'+ '|'.join(f'{stats[q][t]:.3f}' for q in ('return','success','cumulative_return','cumulative_success','mean_success','discovered'))+'|')
    assert len(full)==(1320 if push else 780)
    pairs=[('FMZ',ref) for ref in ('FMBase','GaussianZ','DID','FMHold','FMReplay' if push else 'FMFixedNoise')]
    pairs+=[('FMZ',ref) for ref in (['Point','FMRandom'] if push else ['FMReplay','Point','FMRandom'])]
    pairs+=[('GaussianZ','GaussianBase'),('FMHold','FMBase'),('FMReplay','FMBase')]
    primary=CONDITIONS[e][0]
    j=1 if push else 0
    for case in CONDITIONS[e]:
        for i,(a,b) in enumerate(pairs):
            delta={}
            label='DID' if b=='DID' else f'{a} − {b}'
            for sp in SPLITS:
                def get(m):return data[case,sp,m]
                x=get(a)-get(b) if b!='DID' else get('FMZ')-get('FMBase')-get('GaussianZ')+get('GaussianBase')
                delta[sp]=x
                for s,t in zip(('all',*SEEDS),(x.mean(0),*x)):
                    low,high=ci(e,t)
                    record=dict(condition=case,split=sp,contrast=label,seed=s)
                    for ix,key in enumerate(('return','success_count')):
                        record.update({key:t[:,ix].mean(),key+'_low':low[ix],key+'_high':high[ix]})
                    contrasts.append(record)
            if case!=primary:continue
            rare=push and (sparse[case,'OOD','FMBase']<10 or (b in ('GaussianZ','DID') and sparse[case,'OOD','GaussianBase']<10))
            decision=assess(e,delta,rare) if i<5 else 'secondary'
            if i<5:status.append(decision)
            u=delta['OOD'][:,:,j]
            low,high=ci(e,u.mean(0))
            def fmt(x):return ' / '.join(f'{v:+.3f}' for v in x.mean((0,1)))
            summary.append(f"|{label}|{fmt(delta['ID'])}|{fmt(delta['OOD'])}|[{low:+.3f}, {high:+.3f}]|{(u.mean(1)>0).sum()}/3|{decision}|")
    specific='passed' if set(status)=={'passed'} else 'rejected' if 'rejected' in status else 'inconclusive'
    verdict=f'{primary} FMZ − FMBase {status[0]} · FM-specific expansion {specific}'
    if push:
        desc='ML1 push-v3, 50 new test tasks. ID is the original goal, OOD is absolute goal x 0.11–0.15. Jitter shifts the starting object x by up to 2cm from episode 2 on both sides. Fixed keeps the initial position. The start that matches the training distribution is Fixed. E28 history MLP and the fixed Sawyer controller. Z is the goal xy estimated at the time of success, and Point is the Gaussian mean. The public maximum reward of 10 signals success. The whole command was recorded, and duplicate execution up to the first success was skipped.'
        rule=f"The primary metric is the number of successes in 10 episodes. OOD at least +0.5, ID at least −0.25, and the cumulative dense Return differences on ID and OOD both non-negative. On Jitter OOD, tasks where any seed succeeded by episode 9: FM {sparse[primary,'OOD','FMBase']}/50, Gaussian {sparse[primary,'OOD','GaussianBase']}/50. Below 10, the contrast is inconclusive as sparse. Resampling in units of the 50 tasks."
    else:
        desc='Symbolic Alchemy axis tasks. ID is shuffled axes, and OOD is an order that groups the same axes. The 48 rules are shared. The per-axis estimators of E11 and the BC+PPO Students each trained on their own were frozen. The set of rules compatible with the public transitions is updated exactly. The input is one set of 16 tokens of 32 dimensions. Success is remembered only on the axis that received reward 15. Replay reuses the correct action of the same axis and therefore succeeds again. FixedNoise keeps the first noise as in training. Differences between models include differences in policy training.'
        rule='The primary metric is the cumulative Return. OOD at least +1, ID at least −1. The 48 rules sharing the same noise are averaged first and the 32 orders are resampled. +1 is a smaller difference than one additional success.'
    lines=[f'# {e} · {TITLE[e]}','',f'**{verdict}**','',setup,'',desc,'',
           'Base draws a new sample every episode, Hold re-estimates with the first-success noise, Random fixes a separate noise, Z fixes the success input, and Replay replays the actions. The switch applies from the episode after a success. FM Euler 16, undiscovered included. DID is the Z−Base of FM minus the Z−Base of Gaussian.',
           '',f'|{primary} contrast|ID ΔReturn / Δ successes|OOD ΔReturn / Δ successes|OOD primary metric 95% interval|Improved seeds|Verdict|','|---|---:|---:|---:|---:|---|',*summary,
           '',rule+' 2,000 paired resamples after averaging over models. A positive OOD lower bound and at least 2 improved seeds are also required. OOD at most 0 or below the ID limit means rejected, and any other unmet condition means inconclusive. FM-specific expansion requires all of the first five contrasts to pass. Uncertainty from new training seeds is not included.',
           '',f'Evaluation {total:,} '+('actual control steps.' if push else 'logical transitions.'),
           '',f'[All episodes]({e}/episodes.md) · [per seed]({e}/by_seed.csv) · [paired intervals]({e}/contrasts.csv) · [design review](../checks/E51-E52-design.md)',*panels,
           '',f'Local W&B {e} · {TITLE[e]}: check cumulative_return, success, cumulative_success against ID/episode, OOD/episode.']
    for name,rows in [('episodes',means),('by_seed',full),('contrasts',contrasts)]:
        csvout(out(e)/(name+'.csv'),rows)
    (out(e)/'episodes.md').write_text('\n'.join(ep)+'\n')
    report(e,lines,verdict,paths,lambda:jobs_reuse(e))

if __name__=='__main__':prepare(sys.argv[1])
