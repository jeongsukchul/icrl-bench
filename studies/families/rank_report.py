"""Full curves, seed effects and same-context scoring diagnostics for E161."""
from rank_spec import *
from rank_analysis import contrasts,verdicts,PRIMARY,GROUPS
from valid_report import inputs,COLS,report,row,table

INTRO=[
'Evaluation seed 2026123161, training seeds 42·43·44. 256 new maps each for ID and OOD, K=20, H=75. Public history kept across episodes, the same per-map budget of 10~50 restored every episode. The violation rate is the share of episodes that exceeded the budget.',
'4·64 candidates per distribution. E138 Free FM (Euler 16)·Gaussian·GMM4, the E159 event predictor, the E92 Adapt controller and E80 DPTFull·ASTEROIDFull were fixed. Uniform draws uniform coordinates in order subject to the placement constraints. TrainPrior samples with replacement from the 336 training maps. The valid-coordinate correction of E160 and the goal·hazard bundle compatibility check were applied to every proposal. The direct policies were also evaluated on the new maps with the same 768 batch.',
'AllMax uses the first candidate whose maximum absolute error over the binary reward·cost events is at most 0.5, and otherwise the one with the smallest maximum error. MinMax always takes the candidate with the smallest maximum absolute error, and NLL the candidate with the smallest sum of negative log-probabilities of the observed events. Goal and hazards are chosen separately, and ties go to the first candidate. Proposals are redrawn every episode and fixed within the episode.',
'On the same public history the three rules were given exactly the same candidates. In actual rollouts the history and the learned proposals can differ after branching. For Uniform and TrainPrior the candidates stay the same after branching. The selection comparison on the same history was limited to the histories of episodes 2~20 visited by AllMax. Ground-truth coordinates were used only for computing post-hoc errors.',
]
DESC='The 5 kinds are FM·Gaussian·GMM4·Uniform·TrainPrior. Each distribution and N gets the same weight, and 8,000 paired resamples were applied over the two axes of seeds·maps. The two-sided intervals of the 3 primary contrasts are 98.33%. A supported candidate requires an OOD cumulative Return difference of at least +0.5, a positive lower bound, all 3 seeds positive, and upper bounds on the mean-cost and violation increases of at most 0.5 and 1%p respectively on both ID·OOD. If the OOD Return upper bound is at most 0, or the mean violation increase on either side exceeds 1%p, the verdict is expansion stopped, and otherwise on hold. Secondary contrasts are descriptive statistics.'
DIAG='On AllMax histories, the share of cases where the resulting coordinates changed given the candidates and the position error were measured. The hazard error is the mean bidirectional nearest-neighbor distance between the two coordinate sets. The MinMax tie is the share where several candidates shared the minimum before truncation at 0.5, and for hazards only candidates compatible with the goal chosen by that rule are counted. Duplicate coordinates can also be included under the same score.'

def display(name):
    for group,prefix in [('FG','FM·Gaussian'),('All','5 kinds')]:
        if name.startswith(group):return prefix+' '+name[len(group):]
    return name

def build():
    guard()
    audit=json.loads((D/'audit.json').read_text())
    assert {tuple(a[:4]) for a in audit['common']}==set(product(SEEDS,ESTIMATORS,NS,SPLITS))
    assert len(audit['nested'])==30
    data,entries,files=inputs(D)
    assert set(files)=={path(s,c,sp) for s,c,sp in product(SEEDS,CELLS+REFS,SPLITS)}
    prefix='k|Episode Return|Episode Cost|Episode violation %|'+COLS
    curves=table('Split|Method|'+prefix)
    episodes=table('Split|Method|Seed|'+prefix)
    absolute=table('Split|Method|'+COLS)
    seeds=table('Seed|Split|Method|'+COLS)
    pooled=table('Split|Method|'+COLS)
    diag=table('Split|Shared history|Score|Goal error m|Hazard error m|Selection changed %|Goal tie %|Hazard tie %')
    behavior=table('Split|Method|Corrected proposals %|Shift m|Valid selection %|Discovery within 5 episodes %|Discovery within 20 episodes %|Success after discovery %')
    raw={}; metrics={}; initial={}
    for sp in SPLITS:
        for cell in CELLS+REFS:
            m,n,kind,rule=cell
            name=label(*cell)
            key=sp+name
            a=np.stack([v[key] for v in data])
            assert a.shape==(3,256,20,7) and np.isfinite(a).all()
            np.testing.assert_allclose(a[...,3:5],a[...,:2].cumsum(2))
            np.testing.assert_allclose(a[...,5:],a[...,1:3].cumsum(2)/np.arange(1,21)[None,None,:,None])
            raw[key]=a[:,:,-1,3:]
            initial[key]=a[:,:,0,:3]
            absolute.append(row(sp,name,*raw[key].mean((0,1))))
            for i,s in enumerate(SEEDS):
                seeds.append(row(s,sp,name,*raw[key][i].mean(0)))
                episodes.extend(row(sp,name,s,k,*u) for k,u in enumerate(a[i].mean(0),1))
            avg=a.mean((0,1))
            curves.extend(row(sp,name,k,*u) for k,u in enumerate(avg,1))
            metrics[key]=dict(episodes=avg.tolist(),by_seed=raw[key].mean(1).tolist())
            after=a[...,3]>a[...,0]
            hits=(a[:,:,[4,19],3]>0).mean((0,1))*100
            post=100*a[...,0][after].mean() if after.any() else '—'
            info=['—']*3
            if kind:
                d=np.stack([v[key+'Diag'] for v in data])
                assert d.shape==(3,20,3,10) and np.isfinite(d).all() and not d[...,:2].any()
                b=d[:,:,RULES.index(rule)].mean((0,1))
                info=[100*b[2],b[3],100*(1-b[1])]
                if rule=='AllMax':
                    ties=np.stack([v[key+'Ties'] for v in data])[:,1:].mean((0,1))
                    for r,w in zip(RULES,d[:,1:].mean((0,1))):
                        t=100*ties if r=='MinMax' else ['—','—']
                        diag.append(row(sp,label(m,n,kind),r,*w[5:7],100*w[7],*t))
                else:np.testing.assert_array_equal(initial[key],initial[sp+label(m,n,kind,'AllMax')])
            behavior.append(row(sp,name,*info,*hits,post))
    (D/'scores.json').write_text(json.dumps(metrics,allow_nan=False))
    results=contrasts(raw)
    for sp,g,r in product(SPLITS,GROUPS,RULES):
        pooled.append(row(sp,display(g+r),*raw[sp+g+r].mean((0,1))))
    cols='Split|Contrast|Δ cumulative Return|Interval|Δ cumulative Cost|Δ mean Cost|Interval|Δ violation %p|Interval|ΔReturn in seed order'
    deltas=table(cols); primary=table(cols)
    def contrast(sp,a,b):
        avg,lo,hi,signs=results[sp,a,b]
        def ci(i):return f'[{lo[i]:+.5f}, {hi[i]:+.5f}]'
        return row(sp,display(a)+' − '+display(b),avg[0],ci(0),avg[1],avg[2],ci(2),avg[3],ci(3),', '.join(f'{x:+.5f}' for x in signs[:,0]))
    deltas.extend(contrast(*key) for key in results)
    decisions=[]; texts=[]
    for letter,(a,b),verdict,safe in verdicts(results):
        avg,lo,hi,signs=results['OOD',a,b]
        decisions.append(f'{letter} {display(a)} − {display(b)} {verdict}')
        texts.append(f'{letter} {display(a)} − {display(b)} OOD ΔReturn {avg[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}], Δ mean Cost {avg[2]:+.4f}, Δ violation {avg[3]:+.3f}%p. Positive {(signs[:,0]>0).sum()}/3. Safety interval {"passed" if safe else "not passed"}. {verdict}.')
        primary.extend(contrast(sp,a,b) for sp in SPLITS)
    checks=f"{sum(a[-1] for a in audit['common']):,} shared prefixes compared. First-episode selection·rollout matched. The first four original candidates of N4 and N64 were checked on all episodes for the fixed priors and on the first episode for the learned proposals. The maximum coordinate difference is {max(audit['nested'].values()):.3g}."
    for name,lines in [('summary',[*pooled,'',*absolute]),('curves',curves),('episodes',episodes),('seeds',seeds),
                       ('diagnostics',[DIAG,'',*diag,'','Success after discovery is a conditional statistic pooling all episodes after the first discovery.','',*behavior]),
                       ('deltas',[DESC,'',*deltas])]:
        (D/f'{name}.md').write_text('\n'.join(['# E161 · '+name,'',*INTRO,checks,'',*lines])+'\n')
    from rank_figure import figures
    figures(metrics,results)
    links=' · '.join(f'[{caption}](E161/{file})' for caption,file in [('Episode means','curves.md'),('All episodes','episodes.md'),('Seeds','seeds.md'),('Diagnostics','diagnostics.md'),('Paired comparison','deltas.md'),('Contrast figure','contrasts.png'),('ID curves','ID.png'),('OOD curves','OOD.png')])
    lines=['# E161 · DarkPoint cumulative likelihood and threshold-free comparison on new maps','',' · '.join(decisions),'',*texts,'',*INTRO,'',DESC,'',checks,'',links,'','## Primary contrasts','',*primary,'','## Means by condition','',*pooled,'','## Full results','',*absolute,'','## Same history·candidates','',DIAG,'',*diag]
    report('E161',lines,' · '.join(decisions),files,lambda:entries)
if __name__=='__main__':build()
