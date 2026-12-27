"""Primary endpoints on all goals, including tasks with no success."""
from grid_report import *

def decide(e,delta,ci):
    if e=='E53':
        start=delta['ID'].mean()
        x=delta['OOD']
        if x.mean()>=.5 and ci[0]>0 and (x.mean(1)>0).sum()>=2 and start>=-.25:return 'passed'
        if ci[1]<.5 or start<-.25:return 'rejected'
    else:
        x=delta['ID']
        if x.mean()>=.01 and ci[0]>0:return 'passed'
        if ci[1]<.01:return 'rejected'
    return 'inconclusive'

def joint(stats):
    return 'passed' if set(stats)=={'passed'} else ('rejected' if 'rejected' in stats else 'inconclusive')

def interval(x,seed):
    v=x.mean(0)
    index=np.random.default_rng(seed).integers(len(v),size=(2000,len(v)))
    return np.quantile(v[index].mean(1),[.025,.975])

def prepare(e):
    mod=spec(e)
    grid=e=='E53'
    k=mod.K
    assert sha(mod.OUT/'registered.md')==sha(mod.PROTOCOL)
    title='XLand-MiniGrid-R1-9x9' if grid else 'ASTEROID Darkroom'
    setup=f'Evaluation seed {mod.ES}, training seeds 42·43·44, K={k}. History kept across episodes. Cost, budget and violation rate not defined. '
    if grid:
        setup+='1–2 ID rules, 3 OOD, 256 tasks per split from the existing E14 rules, H=243. Layout, action and estimation keys were newly drawn. Fresh resets the layout every episode, Fixed reuses the first layout.'
        desc='The existing 30M PPO Student was frozen. The goal is public and the transition rule is hidden. For each 81-step unit, one 64-dimensional code is computed from the history and the current observation. FM Euler 32. Z is the per-block code executed in the successful episode, and Replay is the actual actions up to success. The remaining span is Base. Fixed also changes the action random numbers every episode. A/A and fixed-layout action key replication were confirmed on FM·Gaussian of ID 42. Differences in policy training per family remain.'
        rule='Passed when Fresh has OOD cumulative Return +0.5 or more, a positive lower bound, improvement in 2/3 or more seeds, and ID −0.25 or more. Rejected on the practical criterion if the upper bound is below +0.5 or ID is below −0.25. Everything else is inconclusive. FM-specific expansion is considered only if all of the first five comparisons pass.'
    else:
        setup+='Easy 10×10 H100 with 20 untrained goals, Hard 20×20 H200 with 80 untrained goals. ID starts from the original (0,0), and OOD is a self-check that changes only the start uniformly every episode with the same goal.'
        desc='In the original environment, each step on the goal cell gives +1. An episode success is receiving reward at least once. The common Student learned the expert actions of the training goals by BC. The estimator predicts goal xy directly from the visited cells and the reward-observed cells and flags, rounding once per episode. FM Euler 16. Z is the proposed cell of the successful episode, and Memory is the actual reward cell. UniformMemory proposes unvisited cells uniformly and then remembers the reward cell. Oracle receives the actual goal. Trained on synthetic exploration histories; the full ASTEROID algorithm was not reproduced. Gaps in the training goals and the absence of within-episode re-estimation can limit exploration.'
        rule='Passed if the cumulative Return difference on the official-start ID divided by K×H is +0.01 or more with a positive lower bound, rejected on the practical criterion if the upper bound is below +0.01, otherwise inconclusive. FM-specific expansion is considered only if all of the first five comparisons pass on both difficulties.'
    data={}
    arrays=[]
    full=[]
    avg=[]
    diagnostics=[]
    panels=[]
    tables=[f'# {e} · {title} all episodes','',setup]
    for case,sp in product(mod.CASES,SPLITS):
        runs=[load_grid(e,s,case,sp) for s in SEEDS]
        for d in runs[1:]:
            eq(d[2],runs[0][2])
            if grid:eq(d[3],runs[0][3])
        for s in SEEDS:arrays.extend(paths(e,s,case,sp))
        panels+=['',f'## {case} · {sp}','','|Method|Cumulative Return|Successful episodes|Discovered %|First re-reach %|42 Return|43|44|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for i,m in enumerate(names(e)):
            r=np.stack([v[0][i] for v in runs])
            y=r>0
            data[case,sp,m]=r.sum(2)
            met=metrics(r.reshape(-1,k))
            tables+=['',f'## {case} · {sp} · {m}','','|k|Return|Success %|Cumulative Return|Cumulative successes|Cumulative mean success %|Discovered %|','|---|---:|---:|---:|---:|---:|---:|']
            for t in range(k):
                avg.append(dict(condition=case,split=sp,method=m,episode=t+1,**{a:v[t] for a,v in met.items()}))
                tables.append(f'|{t+1}|'+ '|'.join(f'{met[q][t]:.4f}' for q in ('return','success','cumulative_return','cumulative_success','mean_success','discovered'))+'|')
            den=hits=0
            for s,v,z in zip(SEEDS,runs,r):
                b=metrics(z)
                for t in range(k):full.append(dict(condition=case,split=sp,method=m,episode=t+1,seed=s,**{a:x[t] for a,x in b.items()}))
                f=first_hit(z)
                first=f[:,None]+1==np.arange(k)
                seen=f[:,None]<np.arange(k)
                den+=first.sum()
                hits+=(z[first]>0).sum()
                ref=next((a+'Base' for a in ('FM','Gaussian') if m.startswith(a)),m)
                if m in ('PointZ','PointMemory'):ref='Point'
                if m=='DirectZ':ref='Direct'
                base=v[0][names(e).index(ref)]
                eq(first_hit(base),f)
                eq(z[~seen],base[~seen])
                rec=dict(condition=case,split=sp,method=m,seed=s,found=int((f<k).sum()),tasks=len(f),
                         first_episode_sum=int((f[f<k]+1).sum()),successful_episodes=int((z>0).sum()),
                         success_steps_sum=int(v[1][i][z>0].sum()),next_count=int(first.sum()),
                         next_success=int((z[first]>0).sum()),exposure=int(seen.sum()),later_gain=float((z-base)[seen].sum()))
                if grid:
                    rec['variance']=v[4][i].mean()
                else:
                    _,test=D.grids(D.CASES[case][0])
                    proposal=v[5][i]
                    j=np.where(f<k)[0]
                    rec.update(bc_accuracy=v[4],first_match=int((proposal[j,f[j]]==test[j]).all(1).sum()),
                               initial_test=int((proposal[:,None,0]==test[None]).all(2).any(1).sum()),
                               repeated_prior=int(v[6][i][~seen].sum()),search_count=int((~seen).sum()))
                diagnostics.append(rec)
            revisit=f'{hits*100/den:.2f}' if den else '—'
            panels.append(f"|{m}|{r.sum(2).mean():.3f}|{y.sum(2).mean():.3f}|{100*y.any(2).mean():.2f}|{revisit}|"+'|'.join(f'{a:.3f}' for a in r.sum(2).mean(1))+'|')
    assert len(full)==len(names(e))*len(SEEDS)*len(mod.CASES)*len(SPLITS)*k
    controls=['FMBase','GaussianZ','DID','FMHold','FMReplay'] if grid else ['FMBase','GaussianZ','FMRandom','UniformMemory','FMMemory']
    pairs=[('FMZ',m) for m in controls]+[('GaussianZ','GaussianBase'),('FMHold','FMRandom'),('FMRandom','FMBase')]
    pairs+=([('PointZ','Point'),('DirectZ','Direct'),('FMZ','Direct'),('FMZ','GMM4')] if grid else [('FMMemory','UniformMemory'),('GaussianMemory','UniformMemory'),('FMZ','FMReplay')])
    primary=[]
    specific=[]
    contrasts=[]
    summary=[]
    for case in mod.CASES:
        scale=1 if grid else k*D.CASES[case][1]
        endpoint='OOD' if grid else 'ID'
        summary+=['',f"### {case} · "+('Cumulative Return difference' if grid else 'Difference relative to max reward (%p)'),'',f'|Contrast|ID|OOD|{endpoint} 95% interval|Improved seeds|Verdict|','|---|---:|---:|---:|---:|---|']
        for i,(a,b) in enumerate(pairs):
            delta={}
            label='DID' if b=='DID' else a+' − '+b
            for sp in SPLITS:
                def get(m):return data[case,sp,m]
                x=get(a)-get(b) if b!='DID' else get('FMZ')-get('FMBase')-get('GaussianZ')+get('GaussianBase')
                delta[sp]=x/scale
                lo,hi=interval(x,mod.ES)
                contrasts.append(dict(condition=case,split=sp,contrast=label,delta=x.mean(),low=lo,high=hi,
                                      seed42=x[0].mean(),seed43=x[1].mean(),seed44=x[2].mean()))
            ci=interval(delta[endpoint],mod.ES)
            status='auxiliary'
            if i<5 and case!='Fixed':
                status=decide(e,delta,ci)
                specific.append(status)
                if i==0:primary.append(status)
            mul=1 if grid else 100
            summary.append(f"|{label}|{mul*delta['ID'].mean():+.3f}|{mul*delta['OOD'].mean():+.3f}|[{mul*ci[0]:+.3f}, {mul*ci[1]:+.3f}]|{(delta[endpoint].mean(1)>0).sum()}/3|{status}|")
    if grid:
        for sp in SPLITS:
            def diff(c):return data[c,sp,'FMZ']-data[c,sp,'FMHold']
            x=diff('Fixed')-diff('Fresh')
            summary.append('')
            summary.append(f'{sp} auxiliary Fixed−Fresh difference of (Z−Hold) {x.mean():+.3f}.')
    verdict=f"Fixing the successful proposal (FMZ−FMBase) {joint(primary)} · FM-specific expansion {joint(specific)}"
    notes=[]
    for case,sp in product(mod.CASES,SPLITS):
        subset=[r for r in diagnostics if (r['condition'],r['split'])==(case,sp)]
        def tot(label,key):return sum(q[key] for q in subset if q['method']==label)
        if grid:
            notes.append(f"{case} {sp} FMZ Return change per reused episode {tot('FMZ','later_gain')/max(1,tot('FMZ','exposure')):+.4f}, per-coordinate mean variance estimated from two Base samples FM {tot('FMBase','variance')/3:.5f}, Gaussian {tot('GaussianBase','variance')/3:.5f}.")
        else:
            notes.append(f"{case} {sp} proposed-cell matches among FM first discoveries {tot('FMBase','first_match')}/{tot('FMBase','found')}, re-proposals of cells visited before discovery {tot('FMBase','repeated_prior')}/{tot('FMBase','search_count')}.")
    lines=[f'# {e} · {title}','',f'**{verdict}**','',setup,'',desc,'',
           'Base re-estimates every episode, Hold uses the success noise with the updated history, Random a separate fixed noise, Z the successful proposal, and Replay the commands of the successful episode. Intervention starts after the first success. All cumulative values include undiscovered tasks. First re-reach is the fraction succeeding again among tasks that have a next episode right after the first success.',
           '',rule+' 2,000 paired resamples per task after the model mean. Training-seed uncertainty is not included.',
           '',f'[All episodes]({e}/episodes.md) · [Per seed]({e}/by_seed.csv) · [Paired intervals]({e}/contrasts.csv) · [Discovery and reuse]({e}/exposure.csv) · [Design review](../checks/{e}-design.md)',
           *summary,'',*notes,*panels,'','In local W&B, check cumulative_return, success, cumulative_success against ID/episode and OOD/episode.']
    if grid:lines+=['DID is the Z−Base of FM minus the Z−Base of Gaussian.']
    else:lines+=['For training loss, check train/fm_mse, train/gaussian_nll, train/point_mse against train/update under train. Each point is a mean of 20 updates.']
    for name,rows in [('episodes',avg),('by_seed',full),('contrasts',contrasts),('exposure',diagnostics)]:
        csvout(mod.OUT/(name+'.csv'),rows)
    (mod.OUT/'episodes.md').write_text('\n'.join(tables)+'\n')
    report(e,lines,verdict,arrays,lambda:grid_jobs(e))
if __name__=='__main__':prepare(sys.argv[1])
