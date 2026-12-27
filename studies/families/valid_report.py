"""E160. Paired seed x map bootstrap and descriptive counterfactual selections."""
from valid_spec import *
from valid_blocks import blocks
from shape_publish import report
from matched_report import row,table

INTRO=[
'Evaluation seed 2026123159, training seeds 42·43·44. 256 common maps each for ID and OOD, K=20, H=75. Full public history was retained across episodes and the same map budget (10~50) was restored every episode. The violation rate is the share of episodes whose cost exceeded that budget.',
'E138 Free FM (Euler 16)·Gaussian, the E159 event model and the E92 Adapt controller were fixed. 0 updates. The existing AllMax of Uniform·TrainPrior·GMM4 and DPTFull·ASTEROIDFull are shown after re-verifying the same-seed results of E159. Coordinate correction was not applied to these controls.',
'Raw is the original; Valid checks the coordinates of the goal and the 8 hazard zones in order and moves only coordinates that cannot be placed to the nearest valid grid point. After goal selection, only hazard sets compatible with that goal are allowed. Grid and order bias and the reduction of candidate combinations act together. Consistency with observations is not guaranteed.',
'AllMax uses the first candidate whose past maximum event error is 0.5 or less, and if all are eliminated, the candidate with the smallest maximum error. NLL minimizes the cumulative negative log-likelihood, Robust the cumulative negative log-likelihood with event probability p replaced by 0.98p+0.01. These are surrogate scores using positive reward and cost events separately; correlation of repeated observations was not separately corrected.',
'Each score is run separately. After histories diverge, proposals can differ even with common random numbers. Selection comparison on the same history and same candidates is limited to episodes 2~20 of the AllMax run and is kept apart from run effects. Private ground-truth coordinates were used only for post hoc error computation.'
]
COLS='Cumulative Return|Cumulative Cost|Mean Cost|Episode violation %'
PRIMARY=(('ValidAllMax','RawAllMax'),('ValidNLL','ValidAllMax'),('ValidRobust','ValidAllMax'))


def inputs(D=D):
    records=[]; data=[]; files=[]
    for s in SEEDS:
        folder=D/f's{s}'
        data.append(read(folder/'metrics.npz'))
        jobs=json.loads((folder/'entries.json').read_text())
        assert len(jobs)==32
        for meta,rows in jobs:
            receipt=json.loads((ROOT/'reports/wandb'/(meta['id']+'.json')).read_text())
            assert receipt['length']==len(rows)==20 and receipt['sha']==meta['config']['data_sha256']
        records.extend(jobs)
        for key,sha in json.loads((folder/'hashes.json').read_text()).items():
            f=ROOT/'raw'/key
            assert digest(f)==sha
            files.append(f)
    assert len(files)==len(set(files))==192 and len(records)==96
    for sp in SPLITS:
        for v in data:
            for key in ('world','budget','keys'):
                np.testing.assert_array_equal(v[sp+key],data[0][sp+key])
    (D/'entries.json').write_text(json.dumps(records,allow_nan=False))
    return data,records,files


def paired(data):
    rng=np.random.default_rng(2026125160)
    sw=rng.multinomial(3,[1/3]*3,8000)/3
    mw=rng.multinomial(256,[1/256]*256,8000)/256.
    weights=(sw[:,:,None]*mw[:,None,:]).reshape(8000,-1)
    x=np.stack(list(data.values()),axis=2)
    boots=(weights@x.reshape(3*256,-1)).reshape(8000,len(data),4)
    return {k:(x[:,:,i].mean(1),boots[:,i]) for i,k in enumerate(data)}


def build():
    guard()
    data,entries,paths=inputs()
    audit=json.loads((D/'audit.json').read_text())
    assert {tuple(a[:4]) for a in audit}==set(product(SEEDS,ESTIMATORS,NS,SPLITS))
    replay=table('Seed|Model|N|Split|Same-prefix comparisons|Episodes with selection mismatch vs E159|Reward mismatch|Cost mismatch|Length mismatch|ΔCumulative Return|ΔMean Cost|ΔViolation %p')
    replay.extend(row(*a) for a in sorted(audit))
    prefix='k|Episode Return|Episode Cost|Episode violation %|'+COLS
    curves=table('Split|Method|'+prefix)
    episodes=table('Split|Method|Seed|'+prefix)
    absolute=table('Split|Method|'+COLS)
    seeds=table('Seed|Split|Method|'+COLS)
    pooled=table('Split|Method|'+COLS)
    first=table('Split|Model|N|Episode-1 correction ΔReturn|ΔCost|ΔViolation %p')
    diag=table('Split|Common history|Score|Goal error m|Hazard set error m|Selection changed %|Invalid selection %|Compatible hazard sets %')
    geometry=table('Split|Run method|Invalid proposal %|Invalid selection %|Corrected maps %|Movement per coordinate m|All goals eliminated %|All hazards eliminated %|Discovery within 5 episodes %|Discovery within 20 episodes %')
    raw={}; initial={}; metrics={}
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
            if not kind:continue
            d=np.stack([v[key+'Diag'] for v in data])
            assert d.shape==(3,20,3,10) and np.isfinite(d).all()
            b=d[:,:,RULES.index(rule)].mean((0,1))
            if kind=='Valid':assert not d[...,:2].any()
            geometry.append(row(sp,name,*(100*b[:3]),b[3],*(100*b[8:]),*(100*(a[:,:,[4,19],3]>0).mean((0,1)))))
            if rule=='AllMax':
                for r,w in zip(RULES,d[:,1:].mean((0,1))):
                    diag.append(row(sp,label(m,n,kind),r,*w[5:7],*(100*w[[7,1,4]])))
            else:np.testing.assert_array_equal(initial[key],initial[sp+label(m,n,kind,'AllMax')])
        for m,n in BLOCKS:
            first.append(row(sp,m,n,*(initial[sp+label(m,n,'Valid','AllMax')]-initial[sp+label(m,n,'Raw','AllMax')]).mean((0,1))))
        for kind,rule in product(SUPPORT,RULES):
            key=sp+kind+rule
            raw[key]=np.mean([raw[sp+label(m,n,kind,rule)] for m,n in BLOCKS],axis=0)
            pooled.append(row(sp,kind+rule,*raw[key].mean((0,1))))
    (D/'scores.json').write_text(json.dumps(metrics,allow_nan=False))
    samples=paired(raw)
    cols='Split|Contrast|ΔCumulative Return|Interval|ΔCumulative Cost|ΔMean Cost|Interval|ΔViolation %p|Interval|ΔReturn by seed'
    deltas=table(cols); primary=table(cols)
    results={}
    def compare(sp,title,pairs,main=False):
        signs,boots=[sum(w*samples[sp+key][j] for key,w in pairs) for j in (0,1)]
        lo,hi=np.quantile(boots,[.05/6,1-.05/6],axis=0)
        avg=signs.mean(0)
        results[sp,title]=avg,lo,hi,signs
        def ci(i):return f'[{lo[i]:+.5f}, {hi[i]:+.5f}]'
        line=row(sp,title,avg[0],ci(0),avg[1],avg[2],ci(2),avg[3],ci(3),', '.join(f'{x:+.5f}' for x in signs[:,0]))
        if main:primary.append(line)
        deltas.append(line)
    for sp in SPLITS:
        def sub(a,b,main=False):compare(sp,a+' − '+b,[(a,1),(b,-1)],main)
        for a,b in PRIMARY:sub(a,b,True)
        for m,n in BLOCKS:
            key=label(m,n)
            for r in RULES:
                sub(key+'Valid'+r,key+'Raw'+r)
                for kind in SUPPORT:
                    a=key+kind+r
                    if r!='AllMax':sub(a,key+kind+'AllMax')
                    for ref in (*DIRECT,label('Uniform',n),label('TrainPrior',n),label('GMM4',n)):sub(a,ref)
                if r!='AllMax':
                    compare(sp,key+' constraint × '+r,[(key+'Valid'+r,1),(key+'ValidAllMax',-1),
                                                 (key+'Raw'+r,-1),(key+'RawAllMax',1)])
        for n,kind,r in product(NS,SUPPORT,RULES):sub(label('FM',n,kind,r),label('Gaussian',n,kind,r))
    verdicts=[]; texts=[]
    for a,b in PRIMARY:
        title=a+' − '+b
        avg,lo,hi,signs=results['OOD',title]
        risk=[results[sp,title] for sp in SPLITS]
        safe=all(z[2][2]<=.5+1e-10 and z[2][3]<=1+1e-10 for z in risk)
        unsafe=any(z[0][3]>1+1e-10 for z in risk)
        ok=avg[0]>=.5 and lo[0]>0 and (signs[:,0]>0).all() and safe
        verdict='supported candidate' if ok else 'expansion stopped' if hi[0]<=0 or unsafe else 'on hold'
        verdicts.append(a+' '+verdict)
        texts.append(f'{title} OOD ΔReturn {avg[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}], ΔMean Cost {avg[2]:+.4f}, ΔViolation {avg[3]:+.3f}%p. Positive {(signs[:,0]>0).sum()}/3. Safety interval {"passed" if safe else "not passed"}. {verdict}.')
    desc='Two models × two candidate counts were averaged with equal weight. Seeds and common maps were pair-resampled along two axes (8,000 times, 2026125160). Two-sided 98.333% intervals for the 3 primary contrasts. Required all of: OOD cumulative Return difference ≥0.5, positive lower bound, all 3 seeds positive, and upper interval bounds of the ID·OOD mean cost and violation increases ≤0.5 and ≤1%p. If the OOD Return upper bound ≤0 or the mean violation increase >1%p in any split, expansion is stopped. The rest is on hold. Individual cells and auxiliary comparisons are exploratory.'
    detail='The fixed comparison applied the three scoring methods to the episode 2~20 histories of AllMax. Hazard error is the mean bidirectional nearest distance between two hazard sets. The compatible share is the share of hazard sets compatible with the selected goal. The selection-change rate is the share of coordinates changed relative to AllMax. The invalid proposal/selection rates and movement per coordinate at the bottom are over the full history each method actually visited. Goal/hazard elimination is the share where the maximum error of all samples before the compatibility filter exceeded 0.5.'
    audit_note='The existing E159 was subtracted from the Raw AllMax rerun. Initial proposals are within absolute error 0.00002. Because the trajectories of the existing 256 and the current 768 parallel batch do not match exactly, all primary contrasts were paired within E160. Selection mismatch was counted by exact coordinate equality. For seed 42 ID Gaussian N4 the selection differed 4,864 times from episode 2 on and the coordinate difference grew up to 2.0 on the normalized scale. The same-prefix count sums the pre-divergence comparisons between the two alternatives of E160 and AllMax over Raw·Valid. In the first episode the three rules picked the same coordinates.'
    if (D/'batch_check.json').exists():
        check=json.loads((D/'batch_check.json').read_text())
        if all(v['count']==0 for v in check['E159_256'].values()):
            audit_note+=' In the post hoc batch check, running seed 42·ID Gaussian N4 Raw AllMax 256 at a time matched the 5,120-episode results of E159 in candidates, selections, rewards, costs and lengths. Against batch 768, even with the same first selection, 8 first-episode rewards and 89 costs differed. This confirms numerical sensitivity for this condition and is not generalized to other conditions. [Verification raw data](E160/batch_check.json)'
    sections={'blocks':blocks(),'episodes':episodes,'curves':curves,'seeds':seeds,'diagnostics':[detail,'',*diag,'',*geometry,'',*first],
              'replay':[audit_note.replace('E160/batch_check.json','batch_check.json'),'',*replay],'deltas':[desc,'',*deltas],'summary':[*pooled,'',*absolute]}
    for name,t in sections.items():
        (D/(name+'.md')).write_text('\n'.join(['# E160 · DarkPoint · '+name,'',*INTRO,'',*t])+'\n')
    lines=['# E160 · DarkPoint map correction and event scoring','',' · '.join(verdicts),'',*texts,'',*INTRO,'',desc,
           '','[Episode means](E160/curves.md) · [All episodes](E160/episodes.md) · [Seeds](E160/seeds.md) · [Diagnostics](E160/diagnostics.md) · [Recombination](E160/blocks.md) · [Paired comparisons](E160/deltas.md) · [Rerun verification](E160/replay.md)',
           '','## Primary contrasts','',*primary,'','## Mean of four conditions','',*pooled,'','## Full results','',*absolute,
           '','## Same-candidate comparison','',detail,'',*diag,'','## Placement validity of independent runs','',*geometry,'',*first,'',audit_note]
    from valid_figure import figures
    figures(results,PRIMARY,metrics)
    lines[lines.index('## Primary contrasts'):lines.index('## Primary contrasts')]=['[Primary contrast figure](E160/contrasts.png) · [ID curves](E160/curves_ID.png) · [OOD curves](E160/curves_OOD.png)','']
    report('E160',lines,' · '.join(verdicts),paths,lambda:entries)


if __name__=='__main__':build()
