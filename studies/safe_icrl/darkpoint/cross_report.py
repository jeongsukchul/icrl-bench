"""Crossed, paired analysis. A history source owns all its rollout outcomes."""
from evidence import HERE,ROOT,METHODS,SPLITS,sha,write,save_csv,require
from decisions import energy_rule,WAIT
import numpy as np

FIELDS=('energy','mean_mse','corrected_mean_mse','sample_mse','variance','coverage90','width90','clip_rate','action_mse')
GM=('entropy','effective_components','max_weight','max_responsibility','top_mse','best_mse','weighted_component_mse','selected_mse')


def load_cell(seed,sp):
    d=ROOT/'matched'/str(seed)
    source=ROOT/'out'/f'inference_{seed}'/(sp+'.npz')
    path=d/f'scores_{sp}.npz'
    trace=d/f'trace_{sp}.npz'
    if not path.is_file() or not trace.is_file():
        return None
    with np.load(trace) as t:
        require(t['original']==sha(source) and t['capture']==sha(HERE/'e07/capture.py') and
                t['replay']==sha(HERE/'e07/replay.py'),trace)
    with np.load(path) as a, np.load(source) as orig:
        require((int(a['seed']),str(a['split']),int(a['eval_seed']),int(a['draws']))==(seed,sp,2026121911,64),path)
        require(a['original']==sha(source) and a['trace_sha']==sha(trace) and a['source']==sha(HERE/'e07/probe.py'),path)
        require(tuple(a['names'])==METHODS and a['checks'].shape==(4,2),path)
        require((a['checks']<=np.array([.001,.01])).all(),path)
        out={k:a[k].astype(float) for k in FIELDS+GM+('weight','responsibility','component_mse','component_std','selected')}
        for k,y in out.items():
            require(np.isfinite(y).all() and (y.shape==(4,4,256,20) if k in FIELDS else y.shape[:3]==(4,256,20)),k)
        for name in ('component_mu','component_sd'):
            y=a[name].astype(float)
            require(y.shape==(4,256,20,4,32) and np.isfinite(y).all(),name)
            if name=='component_sd':
                require((y>0).all(),name)
                out['within_variance']=np.square(y).mean(-1)
            else:
                out['center_rms']=np.sqrt(np.square(y).mean(-1))
        out['responsible_mass']=(out['weight']*out['responsibility']).sum(-1)
        for k in ('weight','responsibility'):
            np.testing.assert_allclose(out[k].sum(-1),1,atol=1e-5)
        require(((out['coverage90']>=0)&(out['coverage90']<=1)).all(),path)
        np.testing.assert_allclose(out['sample_mse'],out['corrected_mean_mse']+out['variance'],atol=2e-5)
        out.update(r=orig['reward'],c=orig['cost'],v=100.*(orig['cost']>orig['budgets'][None,:,None]))
        return out


def analyze():
    rows=[]; mixtures=[]; contrasts=[]; statuses={}
    lines=['# E07 same-history inference and E08 component diagnostics','',
           'Post-hoc analysis reusing E05 · evaluation 2026121911 · 256 tasks each for ID and OOD · K=20 · H=75 · history kept across episodes. The 64 code samples are drawn from identical information in the same episode. The results of the actions taken by the history source are in the [existing curves](../reports/episodes.md). They cannot be interpreted as having been obtained by the offline inference of a different estimator.',
           '','[Full cross curves](cross.csv) · [Component diagnostics](mixture.csv) · [Paired differences](cross_paired.csv)','']
    W=np.random.default_rng(2026121928).multinomial(256,np.ones(256)/256,10000)/256
    for sp in SPLITS:
        data={s:v for s in range(42,47) if (v:=load_cell(s,sp)) is not None}
        statuses[sp]={'complete':list(data),'E07':WAIT,'E08':WAIT}
        lines+=['## '+sp+' · '+str(len(data))+'/5 seeds','']
        if not data:
            lines.append('Waiting for results that have passed verification.\n')
            continue
        for seed,arr in data.items():
            for i,source in enumerate(METHODS):
                for k in range(20):
                    base=dict(split=sp,seed=seed,source=source,k=k+1)
                    for j,label in enumerate(METHODS):
                        rows.append(dict(**base,estimator=label,**{key:arr[key][i,j,:,k].mean() for key in FIELDS},
                                         source_R=arr['r'][i,:,k].mean(),source_C=arr['c'][i,:,k].mean(),source_V=arr['v'][i,:,k].mean()))
                    for comp in range(4):
                        mixtures.append(dict(**base,component=comp,**{key:arr[key][i,:,k].mean() for key in GM+('responsible_mass',)},
                              **{key:arr[key][i,:,k,comp].mean() for key in ('weight','responsibility','component_std','component_mse','within_variance','center_rms')},
                              sampled_rate=(arr['selected'][i,:,k]==comp).mean()))
        def stack(k):
            return np.stack([a[k] for a in data.values()])
        E=stack('energy')[...,15:].mean(-1)
        lines+=['Late energy score over episodes 16–20. Smaller is better. Each row is the estimator of the policy that produced the rollouts.','',
                '|History source|Gaussian|GMM1|GMM4|FM|','|---|---:|---:|---:|---:|']
        for name,row in zip(METHODS,E.mean((0,3))):
            lines.append('|'+name+'|'+'|'.join(f'{x:.4f}' for x in row)+'|')
        lines+=['','|Estimator|Mean MSE¹|Sample MSE|Variance|90% coverage|Interval width|Action MSE|clip rate|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for j,name in enumerate(METHODS):
            vals=[stack(k)[:,:,j,:,15:].mean() for k in ('corrected_mean_mse','sample_mse','variance','coverage90','width90','action_mse','clip_rate')]
            lines.append('|'+name+'|'+'|'.join(f'{v:.4f}' for v in vals)+'|')
        lines+=['','¹ The bias of the mean estimate due to 64 draws was corrected. 90% coverage is based on per-coordinate empirical 5–95 quantiles and gives no joint-distribution guarantee. Action MSE is the difference in the tanh policy mean command between the true code and the drawn code at the starting state.','']
        for name,l,r in [('E07',3,0),('E08',1,2)]:
            # Both hypotheses predict negative differences.
            diff=E[:,:,l]-E[:,:,r]
            per=diff.mean((0,1))
            lo,hi=np.quantile(W@per,[.025,.975])
            st=energy_rule(diff.mean(-1),lo,hi)
            statuses[sp][name]=st
            label=f'{METHODS[l]} − {METHODS[r]}'
            lines.append(f'- {label} · {per.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] · {st}')
            for s,v in zip(data,diff):
                contrasts.append(dict(split=sp,seed=s,contrast=label,overall=v.mean(),**dict(zip(METHODS,v.mean(1)))))
        lines+=['','The task-level 95% interval is the result of 10,000 resamples after averaging over sources and models. It is not a confidence interval for the seed population.',
                '','|GMM4|Effective components|Max weight|Max responsibility|Top-weight component MSE|Nearest component MSE|Responsibility-weighted probability|',
                '|---|---:|---:|---:|---:|---:|---:|']
        for phase,sl in [('episode 1',slice(0,1)),('episodes 16–20',slice(15,20))]:
            vals=[stack(k)[...,sl].mean() for k in ('effective_components','max_weight','max_responsibility','top_mse','best_mse','responsible_mass')]
            lines.append('|'+phase+'|'+'|'.join(f'{v:.4f}' for v in vals)+'|')
        lines+=['','Responsibility is based on the training density using the standardized true code. Per-component MSE is computed with component centers after the transform and range clipping. The last column is Σᵢ wᵢ rᵢ, the inner product of the responsibility r computed after seeing the correct answer and the weight w given without it. within_variance and center_rms in mixture.csv are the mean component variance and the center RMS in standardized coordinates. clip rate is the fraction of coordinates outside [-1,1] before range clipping. The nearest component uses the evaluation-only correct answer.','']
    save_csv("cross.csv",rows);save_csv("mixture.csv",mixtures);save_csv("cross_paired.csv",contrasts)
    write("matched.md",'\n'.join(lines))
    return statuses
