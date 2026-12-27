"""Exploratory paired reanalysis of E130–135. No new model runs."""
from pathlib import Path
from itertools import product
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from prefix_spec import REPO, SEEDS, SPLITS, raw, out
from outcome_report import measure as safe_measure
from transfer_outcome_report import measure, result
from results import curves, LINK

HEADS=('Point','Gaussian','GMM4','FM')
DIRECT=('DPTFull','ASTEROIDFull')
NAMES=('HiddenRoute','DarkPoint','Alchemy','Darkroom10','XLand','Reacher3')
RULES=('The goal y of the first success is preserved and the corridor keeps being estimated.',
       'The xy location of the first success is preserved and the hazard locations keep being estimated.',
       'One rule row confirmed by first receiving 15 points is preserved. OOD is an order change, and the 32 presentation orders of the same rule are resampled as one bundle.',
       'The xy location of the first reward is preserved. On the same 20 untrained goals, OOD changes the start point.',
       'The executed code of the previous success is reused in the next episode. It is extended on consecutive success and re-estimated on failure.',
       'Only the fingertip position that reached the first subgoal is preserved. Overall success means reaching all three goals, so the intervention can also apply before the first overall success.')
PATH=REPO/'research/evidence/20261220_retention'
def table(headers):
    return ['',f'|{headers}|','|'+'---|'*(headers.count('|')+1)]
def row(*fields):
    return '|'+ '|'.join(map(str,fields))+'|'
def signed(x):return f'{x:+.4f}'
def cell(d,keys):
    return ' / '.join(f'{d[k].mean():.4f}' if k in d else '—' for k in keys)
def summary(d):
    return dict(d,R=d['return'].sum(-1))
def after(d):
    num=d['post_opportunities'].sum()
    return f"{100*d['post_successes'].sum()/num:.2f}" if num else '—'

def main():
    PATH.mkdir(exist_ok=True,parents=True)
    lines=['# Effect of retaining first-success information · E130–E135 post-hoc analysis','',datetime.now(ZoneInfo('Asia/Seoul')).strftime('%F %H:%M KST'),
           'With the existing frozen controllers and the same estimators, Base re-estimates from the public history every episode and First reuses the confirmed information. Both conditions keep the public history across episodes. This analysis was done without separate training and does not change the original verdict of each experiment.',
           'Δ is First−Base, and ΔΔ is the Δ of FM minus the Δ of the given estimator. The same evaluation worlds and training seeds were paired per task. The 95% intervals are percentile intervals from 4,000 resamples of evaluation tasks after averaging over training seeds. They do not include training-seed uncertainty, and no multiple-comparison correction was applied. An interval that contains 0 is not evidence of equivalence.',
           'R is the cumulative Return, C the per-episode mean Cost, and V the per-episode budget-exceedance rate (%). The budget is applied independently every episode. Tasks without defined safety metrics are marked with —. DPT and ASTEROID are separate action policies, and the contrast of the success-information intervention is made only within the same estimator.',
           f'[Figure](retention.pdf) · [all episodes](episodes.md) · [per seed](seeds.md) · In [Local W&B]({LINK}), select by config.experiment_id and group by config.method.']
    ep=['# Adaptation curves over all episodes','Success rate and violation rate are in %. The cumulative violation rate is the share of episodes completed so far that exceeded the budget.']
    seedrows=['# Results per training seed']
    overview={sp:table('Environment|Point|Gaussian|GMM4|FM') for sp in SPLITS}
    for i,name in enumerate(NAMES,130):
        fn=raw if i<=131 else result
        reader=safe_measure if i<=131 else measure
        avail={h:[s for s in SEEDS if all(fn(i,s,a+h,sp).exists() for a,sp in product(('Base','First'),SPLITS))] for h in HEADS}
        heads=[h for h in HEADS if avail[h]]
        seeds=[s for s in SEEDS if all(s in avail[h] for h in heads)]
        assert seeds and 'FM' in heads
        methods=(*DIRECT,*(a+h for h in heads for a in ['Base','First']))
        ref={};data={}
        for s,m in product(seeds,methods):
            job,d=reader(i,s,m,ref)
            cfg=job[0]['config']
            data[s,m]=d
        k,n,es=cfg['K'],cfg['trials_per_split'],cfg['eval_seed']
        ready=out(i).with_suffix('.md').exists()
        title=f'## E{i} {name} · '+('based on complete reports' if ready else 'provisional')
        info=f"Training {seeds}, evaluation {es}, ID·OOD {n} each, K={k} H={cfg['H']}, history kept across episodes. {RULES[i-130]}"
        if len(heads)<4:info+=' Estimators excluded because the shared seeds are incomplete: '+', '.join(h for h in HEADS if h not in heads)
        for doc in (lines,ep,seedrows):doc+=['',title,info]
        for sp in SPLITS:
            for doc in (lines,ep,seedrows):doc+=['','### '+sp]
            pooled={m:{a:np.stack([data[s,m][sp][a] for s in seeds]) for a in data[seeds[0],m][sp]} for m in methods}
            fields=('R','cost','violation')
            lines+=table('Method|R / C / V|Mean success %|Discovery %|Success after discovery %|ΔR / C / V versus DPT|ΔR / C / V versus ASTEROID')
            ep+=table('Method|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Cumulative successful episodes %|Discovery %')
            seedrows+=table('Seed|Method|R / C / V|Mean success %|Discovery %|ΔR / C / V versus Base of the same estimator')
            for m,d in pooled.items():
                def contrast(a,b):
                    x,y=summary(a),summary(b)
                    return ' / '.join(signed((x[t]-y[t]).mean()) if t in x else '—' for t in fields)
                lines.append(row(m,cell(summary(d),fields),f"{d['success'].mean():.3f}",f"{d['discovered'][...,-1].mean():.3f}",after(d),*(contrast(d,pooled[base]) for base in DIRECT)))
                for s in seeds:
                    sd=data[s,m][sp]
                    seedrows.append(row(s,m,cell(summary(sd),fields),f"{sd['success'].mean():.3f}",f"{sd['discovered'][:,-1].mean():.3f}",contrast(sd,data[s,m.replace('First','Base')][sp]) if m.startswith('First') else '—'))
                cv=curves({a:x.mean(0) for a,x in d.items()})
                for t in range(k):
                    ep.append(row(m,t+1,*(f'{cv[a][t]:.5f}' if a in cv else '—' for a in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success','mean_success','discovered'))))
            size=48 if i==132 else n
            w=np.random.default_rng(es).multinomial(size,np.ones(size)/size,4000)/size
            def ci(x):
                y=x.mean(0)
                if i==132:
                    group=ref[sp,'world'].astype(int)
                    np.testing.assert_array_equal(np.bincount(group),np.full(48,32))
                    y=np.bincount(group,weights=y)/32
                lo,hi=np.quantile(w@y,[.025,.975])
                return f'[{lo:+.4f}, {hi:+.4f}]'
            delta={}
            lines+=table('Estimator|ΔR / C / V|ΔR 95%|Per-seed ΔR|ΔΔR|ΔΔR 95%|Per-seed ΔΔR|ΔR per episode after the first success')
            for h in heads:
                b,f=pooled['Base'+h],pooled['First'+h]
                if i!=135:
                    before=~b['post_opportunities']
                    for key in ('return','success','length','cost'):
                        if key in b:np.testing.assert_array_equal(b[key][before],f[key][before])
                delta[h]=(f['return']-b['return']).sum(-1)
            overview[sp].append(row(name,*(contrast(pooled['First'+h],pooled['Base'+h]) if h in heads else 'incomplete' for h in HEADS)))
            for h in heads:
                b,f=pooled['Base'+h],pooled['First'+h]
                x=delta[h]; z=delta['FM']-x
                opp=b['post_opportunities'].sum()
                parts=[signed(z.mean()),ci(z), ' / '.join(map(signed,z.mean(1)))] if h!='FM' else ['—']*3
                l=row(h,contrast(f,b),ci(x),' / '.join(map(signed,x.mean(1))),*parts,signed(x.sum()/opp) if i!=135 and opp else '—')
                lines.append(l)
                print(i,sp,l)
            if i!=135 and len(heads)==4:
                shared=np.logical_and.reduce([pooled['Base'+h]['post_opportunities'] for h in heads])
                lines+=['','As a post-hoc diagnostic, only the shared episodes after all four estimators had succeeded at least once on the same seed and the same task were selected. Since the sample selection changes, this cannot be interpreted as a causal estimate of overall performance.']
                lines+=table('Estimator|Episodes after first success, all|Shared episodes|Shared Base episodes R / C / V|Shared First episodes R / C / V|Shared episodes ΔR')
                for head in heads:
                    b,f=pooled['Base'+head],pooled['First'+head]
                    def mean_row(d):
                        return cell({a:v[shared] for a,v in d.items()},('return','cost','violation')) if shared.any() else '—'
                    gain=signed((f['return']-b['return'])[shared].mean()) if shared.any() else '—'
                    lines.append(row(head,b['post_opportunities'].sum(),shared.sum(),mean_row(b),mean_row(f),gain))
    intro=['','## Changes from retaining success information','Each cell is the change in cumulative Return / change in per-episode mean Cost / change in episode violation rate (%p). These are not independent effects but differences with the current estimator and controller combined.']
    for sp in ('OOD','ID'):
        intro+=['','### '+sp]+overview[sp]
    first=next(j for j,t in enumerate(lines) if t.startswith('## E130 '))
    lines[first:first]=intro+['']
    for file,doc in [('episodes',ep),('seeds',seedrows),('README',lines)]:
        path=PATH/(file+'.md')
        tmp=path.with_suffix('.new')
        tmp.write_text('\n'.join(doc)+'\n')
        tmp.replace(path)

if __name__=='__main__':main()
