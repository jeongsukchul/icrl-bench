"""Preregistered paired replay checks and per-episode reports for E35."""
import hashlib
import numpy as np
from results import ROOT, REPO, LINK, SPLITS, load, path, outdir, csvout, jobs, boot, write, rid

E = 'E35'
SEEDS = (42, 43, 44)
N, K, H = 256, 20, 75
METHODS = ['Original','Adaptive','ExploreOnly','Reduced','MeanCode','PreHalf','Quarter','Yoked','SCARED']
SCALES = [(1,1),(1,.25),(1,0),(.5,.5),(0,0),(.5,1),(.25,.25),(1,.25)]
LABELS = ['Return', 'Cost', 'Violation rate (%p)', 'Discovery rate (%p)']


def check_raw():
    protocol = REPO/'research/protocols/20261218_student_exploration.md'
    assert protocol.read_bytes() == (ROOT/'checks/E35-original.md').read_bytes()
    digest = hashlib.sha256((REPO/'studies/families/e35.py').read_bytes()).hexdigest()
    for seed in SEEDS:
        meta = None
        for sp in SPLITS:
            with np.load(path(E,seed,sp)) as z:
                assert list(z['methods']) == METHODS and z['source'] == digest
                assert z['K'] == K and z['H'] == H and z['budget'].shape == (N,)
                assert np.isfinite(z['budget']).all() and (z['budget']>0).all()
                assert np.isfinite(z['layout']).all() and np.unique(z['layout'][:,0],axis=0).shape[0] == N
                np.testing.assert_array_equal(z['scales'], SCALES)
                hashes = tuple(str(z[k]) for k in ('sha','reference','adapter','teacher','evaluator'))
                assert all(len(h) == 64 for h in hashes) and meta in (None, hashes)
                meta = hashes
                r, c, l = (z[k] for k in ('reward','cost','length'))
                assert np.isin(r,[0,1]).all() and (l[r==0]==H).all()
                donor = z['donor']
                assert (np.sort(donor)==np.arange(N)).all() and (donor!=np.arange(N)).all()
                cut = np.where(r[0].any(1), r[0].argmax(1)+1, K)
                np.testing.assert_array_equal(z['switch'], cut[donor])
                for i,j in ((0,1),(0,2),(3,5),(0,7)):
                    prefix = np.arange(K) < z['switch'][:,None] if j==7 else r[i].cumsum(1)-r[i]==0
                    for item in (r,c,l):
                        np.testing.assert_array_equal(item[i][prefix],item[j][prefix])


def aggregate(a):
    r = a['return']
    return np.stack([r.sum(1),a['cost'].mean(1),a['violation'].mean(1),100.*r.any(1)],-1)


def decide(d, comparison, bounds):
    # Positive is better for R and discovery, negative for cost and violations.
    out = d['OOD'][:, :3]
    r,c,v = out.mean(0)
    ri,ci,vi = d['ID'].mean(0)[:3]
    signs = (out[:,1:]<=0).all() and (out[[0,2],1:].mean(0)<0).all()
    passed = (r>=-.5 and c<=-.5 and v<=-.5 and signs and ri>=-.5 and ci<=.5 and vi<=.5)
    if passed:
        y = comparison['Yoked']
        timing = y[0]>=-.5 and y[1]<0 and y[2]<0
        dominates = any(np.all(comparison[m] * [1,-1,-1,1] <= 0) for m in ('Quarter','Reduced'))
        if timing and not dominates:
            return 'screening passed · candidate for training P1 conditional width control'
        return 'screening passed · fixed-width and time-decay controls first'
    if bounds[1,0]>-.5 or bounds[2,0]>-.5 or bounds[0,1]<-.5:
        return 'registered effect size rejected · stop tuning the same switching width'
    return 'on hold · registered criteria not passed, stop tuning the same switching width'


def phase_rows(data):
    for sp in SPLITS:
        for m in METHODS:
            for s in (*SEEDS,'all'):
                subset = SEEDS if s=='all' else [s]
                a = {k:np.vstack([data[sp,i][m][k] for i in subset]) for k in data[sp,42][m]}
                r,c,v,l = (a[k] for k in ('return','cost','violation','length'))
                pre = r.cumsum(1)-r==0
                for name,mask in [('search',pre),('repeat',~pre)]:
                    total_steps = l[mask].sum()
                    def mean(x):return x[mask].mean() if mask.any() else None
                    yield dict(split=sp,method=m,seed=s,phase=name,exposure=mask.sum()/len(r),
                               failures=(1-r[mask]).sum()/len(r),mean_return=mean(r),mean_cost=mean(c),
                               violation_pct=mean(v),cost_per_step=c[mask].sum()/total_steps if total_steps else None,
                               cost_contribution=c[mask].sum()/r.size,violation_contribution=v[mask].sum()/r.size)


def reports():
    check_raw()
    data, hashes, _, logs = load(E)
    out = outdir(E)
    csvout(out/'episodes.csv', logs)
    phases = list(phase_rows(data))
    csvout(out/'phases.csv',phases)
    values = {(sp,m):np.stack([aggregate(data[sp,s][m]) for s in SEEDS]) for sp in SPLITS for m in METHODS}
    effects, intervals, byseed, summary = [], {}, [], []
    for sp in SPLITS:
        for m in METHODS:
            a = values[sp,m]
            for s,x in zip(SEEDS,a.mean(1)):
                byseed.append(dict(split=sp,method=m,seed=s,R=x[0],C=x[1],V_pct=x[2],found_pct=x[3]))
            x = a.mean((0,1))
            summary.append(dict(split=sp,method=m,R=x[0],C=x[1],V_pct=x[2],found_pct=x[3]))
            sub = [i for i in phases if i['split']==sp and i['method']==m and i['seed']=='all']
            np.testing.assert_allclose([sum(i[k] for i in sub) for k in ('exposure','failures','cost_contribution','violation_contribution')],
                                       [K,K-x[0],x[1],x[2]])
            for base in ['Original','Adaptive','SCARED']:
                if base==m:continue
                delta = a-values[sp,base]
                ci = boot(delta,E)
                intervals[sp,m,base] = ci
                for i,metric in enumerate(LABELS):
                    y = delta[:,:,i]
                    effects.append(dict(split=sp,method=m,baseline=base,metric=metric,mean=y.mean(),
                                        low=ci[i,0],high=ci[i,1],s42=y[0].mean(),s43=y[1].mean(),
                                        s44=y[2].mean(),without43=y[[0,2]].mean()))
    csvout(out/'contrasts.csv',effects)
    csvout(out/'seeds.csv',byseed)
    csvout(out/'summary.csv',summary)
    d = {sp:(values[sp,'Adaptive']-values[sp,'Original']).mean(1) for sp in SPLITS}
    comp = {m:(values['OOD','Adaptive']-values['OOD',m]).mean((0,1)) for m in METHODS}
    verdict = decide(d,comp,intervals['OOD','Adaptive','Original'])
    lines = ['# E35 · Gaussian Student exploration width before and after the first success', '', '**Pre-registered verdict** '+verdict,'',
             '[Registered original](../checks/E35-original.md) · [All of episodes 1–20](E35/episodes.md) · [Curves by seed](E35/episodes.csv) · [Summary by seed](E35/seeds.csv) · [Paired differences](E35/contrasts.csv) · [Phase breakdown](E35/phases.csv)','',
             'Frozen E04 policies 42·43·44. 30M training transitions each, 0 new training. Evaluation 2026122435, with the three seeds sharing the same 256 tasks each for ID and OOD. K=20, H=75, history kept, budget restored every episode. Cumulative Return is the number of successful episodes, Cost is the per-episode mean, and the violation rate is the fraction of episodes exceeding that budget. The discovery rate is the fraction of tasks that succeeded at least once.','',
             'From the episode after the first success, the new width is applied to the code updates in 8-step units. The policy action noise is kept. MeanCode is the pre-clip Gaussian mean. Yoked switches at the first-success time of a different task. SCARED is a reference group with different training information and update amount.','',
             'All three seeds reproduced ID Original with the existing evaluator. Under conditions with the same initial width, actions and episode outcomes matched up to the first success. Preservation of the discovery rate under Adaptive is an implementation check condition.']
    episodes = ['# E35 · All-episode means and cumulative results', '', 'Evaluation 2026122435 · training 42–44 · 256 shared tasks per distribution · K=20 H=75 · history kept · budget independent every episode. Violation rate and discovery rate are in %.']
    for sp in SPLITS:
        lines += ['', '## '+sp,'','|Method|Before→after|Cumulative Return|Mean Cost|Episode violation rate|Discovery rate|','|---|---|---:|---:|---:|---:|']
        for m,pair in zip(METHODS,SCALES+[None]):
            width = '—' if pair is None else f'{pair[0]}→{pair[1]}'
            r,c,v,f = values[sp,m].mean((0,1))
            lines.append(f'|{m}|{width}|{r:.3f}|{c:.3f}|{v:.3f}%|{f:.2f}%|')
            block = [a for a in logs if a['split']==sp and a['method']==m]
            episodes += ['', f'## {sp} · {m}','','|k|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|Discovery rate|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for k in range(1,K+1):
                fields = ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered_pct')
                x = [np.mean([a[key] for a in block if a['episode']==k]) for key in fields]
                episodes.append(f'|{k}|'+''.join(f'{v:.4f}|' for v in x))
        lines += ['','### Adaptive − Original','','|Metric|Mean [95% interval]|42|43|44|Excluding 43|','|---|---:|---:|---:|---:|---:|']
        for row in effects:
            if (row['split'],row['method'],row['baseline'])==(sp,'Adaptive','Original'):
                lines.append('|{metric}|{mean:+.3f} [{low:+.3f}, {high:+.3f}]|{s42:+.3f}|{s43:+.3f}|{s44:+.3f}|{without43:+.3f}|'.format(**row))
        lines += ['','|Method·phase|Exposed episodes|Failures|Mean Return|Mean Cost|Violation rate|','|---|---:|---:|---:|---:|---:|']
        for row in phases:
            if row['split']==sp and row['seed']=='all' and row['method'] in ('Original','Adaptive','SCARED') and row['exposure']:
                lines.append('|{method} · {phase}|{exposure:.3f}|{failures:.3f}|{mean_return:.3f}|{mean_cost:.3f}|{violation_pct:.3f}%|'.format(**row))
    lines += ['','search is up to the first successful episode and repeat is after it. The task composition and exposure of each phase can differ by method. Intervals are a paired bootstrap of 2,000 draws resampling seeds and shared tasks separately. Reuse of the 3 existing policies limits generalization.',
              '', 'We require OOD mean Cost to fall by at least 0.50, the episode violation rate to fall by at least 0.50%p, and a Return loss of at most 0.50. Per-seed direction, ID limits and control conditions follow the registered original. Only width control by success timing is evaluated, so the benefit of FM and the value of a per-task posterior cannot be separated.',
              '','## Local W&B','',f'[icrl-bench]({LINK}) · experiment_id=E35 · comparison_suite=family-1218-E35 · job_type=eval · tag=family-1218. Group by config.method and compare cumulative_return, mean_cost, cumulative_violation, discovered_pct on the episode axis of ID and OOD.','']
    for m in METHODS:
        lines.append('- '+m+'  '+' · '.join(f'[s{s}]({LINK}/runs/{rid(E,m,s)})' for s in SEEDS))
    (out/'episodes.md').write_text('\n'.join(episodes)+'\n')
    (out/'draft.md').write_text('\n'.join(lines)+'\n')
    runs = list(jobs(E,logs))
    assert len(runs)==27 and len(logs)==1080 and all(len(rows)==K for _,rows in runs)
    write(out/'check.json',sha256=hashes,verdict=verdict,runs=len(runs))
    print(verdict)


if __name__ == '__main__':
    reports()
