"""E123. Each successful history contributes once, regardless of sample count."""
from functools import lru_cache
from itertools import product
import json
from reward_transfer import *
from shape_publish import report,package
from prefix_spec import TASKS

D=out(123)
def path(e,s,m,sp):return raw(123,s,TASK[e]+m,sp)
@lru_cache(None)
def get(e,s,m,sp):
    with np.load(path(e,s,m,sp)) as f:d=dict(f)
    assert d['seed']==s and d['task']==e and d['method']==m and d['split']==sp
    assert d['eval_seed']==ES[0] and d['protocol']==digest(PLAN)
    for src in SOURCES:
        a=extract(d,src)
        assert len(a['worlds'])==TASKS[e][1]
        idx=a['index']
        assert np.array_equal(idx,np.where((a['reward']>=1).any(1))[0])
        if m!=HEADS[0]:
            ref=extract(get(e,s,HEADS[0],sp),src)
            for key in ('index','goal','worlds','lengths','reward','first_episode','prefix_hash','valid_late'):
                np.testing.assert_equal(a[key],ref[key])
        for i in range(3):
            x=a['samples_'+str(i)]
            t=a['2000_'+str(i)]
            assert np.isfinite(t).all() and np.isfinite(x).all()
            if not i:np.testing.assert_equal(x[:,0],x[:,1])
            np.testing.assert_allclose(np.abs(x-a['goal'][:,None,None,:]).mean((2,3)),t[:,:,0],atol=1e-6)
            if len(x):
                z=x[0].astype(float)
                penalty=.5*np.abs(z[:,None]-z[:,:,None]).mean((1,2,3))
                np.testing.assert_allclose(t[0,:,0]-penalty,t[0,:,1],atol=1e-6)
    return d

def extract(d,src):return {k[len(src)+1:]:v for k,v in d.items() if k.startswith(src+'_')}
def cell(e,s,m,sp,src,phase=1,step=2000):
    a=extract(get(e,s,m,sp),src)
    x=a[f'{step}_{phase}']
    return x[a['valid_late']] if phase==2 else x

def training(e,s,m):
    name=TASK[e]+m
    dest=modeldir(123,s)
    info=json.loads((dest/(name+'.input.json')).read_text())
    final=json.loads((dest/(name+'.json')).read_text())
    assert final['sha']==digest(dest/(name+'.msgpack'))
    assert info['protocol']==final['protocol']==digest(PLAN)
    assert final['rows'][-1]['train/updates']==2000
    return info,final['rows']

def jobs():
    guard(123)
    for e,s in product(TASK,SEEDS):
        meta_data=[training(e,s,m)[0] for m in HEADS[:-1]]
        for k in ('shared_init','sha256','n_steps','archive_n'):assert len({i[k] for i in meta_data})==1
        for m in HEADS:
            task=TASK[e]
            cfg=dict(environment=task,evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),eval_seed=ES[0],
                     K=TASKS[e][2],H=2 if e==90 else TASKS[e][3],trials_per_split=TASKS[e][1],
                     retained_history=True,sources=list(SOURCES),draws=32,head=m)
            def make(typ,rows):
                meta,_=package('E123','Matched reward probes',task+'Gaussian',task+m,s,rows,**cfg)
                if typ=='train':
                    meta['id']+='fit'
                    meta['config']['updates']=2000
                meta['config'].update(comparison_suite='Usage-E123',comparison_variable='success_reward_mask',
                    training_budget='E80/81/84/90 frozen' if m=='OldGaussian' else '2000 x 64, final weights')
                meta['job_type']=typ
                meta['tags']+=['full-history','reward-transfer',task,m]
                return meta,rows
            if m!='OldGaussian':yield make('train',training(e,s,m)[1])
            rows=[]
            for phase in range(3):
                row={'phase':phase}
                for sp,src in product(SPLITS,SOURCES):
                    x=cell(e,s,m,sp,src,phase)
                    p=sp+'/'+src+'/'
                    row[p+'n']=len(x)
                    if len(x):
                        u=x.mean(0)
                        row.update({p+k:float(v) for k,v in dict(mae=u[0,0],masked=u[1,0],mask_delta=u[1,0]-u[0,0],shifted=u[2,0],crps=u[0,1],sd=u[0,2]).items()})
                rows.append(row)
            yield make('diagnostic',rows)
if __name__=='__main__' and sys.argv[1:]==['upload']:
    from e40_stream import main
    main(jobs)

def scores(u):
    return np.asarray([u[0,0],u[1,0],u[1,0]-u[0,0],u[2,0],u[0,1],u[1,1]-u[0,1],u[0,2],u[0,3]])
def cells(e,m,sp,phase=1,step=2000):
    return [cell(e,s,m,sp,src,phase,step) for s,src in product(SEEDS,SOURCES)]
def combine(xs):
    good=[a.mean(0) for a in xs if len(a)]
    return scores(np.mean(good,axis=0)) if good else np.full(8,np.nan)
def fmt(u):return '|'.join(f'{v:.5f}' if np.isfinite(v) else '—' for v in u)
def sign(x):return ', '.join(f'{v:+.4f}' if np.isfinite(v) else '—' for v in x)

def paired_interval(e,sp,other):
    # Conditional on the selected success trajectories. Reuse world indices across sources.
    # For Alchemy, a block is one order with all 48 rules.
    n=TASKS[e][1]
    group=48 if e==90 else 1
    rng=np.random.default_rng(2026122623)
    worlds=rng.multinomial(n//group,np.ones(n//group)/(n//group),size=3000)
    seeds=rng.multinomial(3,np.ones(3)/3,size=3000)
    numerator=np.zeros(3000)
    norm=np.zeros(3000)
    for j,s in enumerate(SEEDS):
        for src in SOURCES:
            a=extract(get(e,s,'FM',sp),src)
            idx=a['index']//group
            if not len(idx):continue
            x=a['2000_1']-cell(e,s,other,sp,src)
            v=x[:,1,0]-x[:,0,0]
            counts=worlds@np.bincount(idx,minlength=n//group)
            totals=worlds@np.bincount(idx,weights=v,minlength=n//group)
            numerator+=seeds[:,j]*totals/np.maximum(counts,1)
            norm+=seeds[:,j]*(counts>0)
    return np.quantile(numerator[norm>0]/norm[norm>0],[.025,.975])

def cross():
    data=[]
    for s in SEEDS:
        with np.load(D/f'cross_{s}.npz') as f:data.append(dict(f))
    result=['# Post-hoc cross-check · HiddenRoute','[Reason for keeping the original verdict](posthoc.md). The histories that succeeded in each source were pooled over all policy seeds and then given identically to each estimator of the 3 training seeds. Per-source means get the same weight. The sample reproduction error of the existing cells was verified to be within 1e−6 absolute. Policy seeds and worlds are not regarded as separate independent samples.','',
     '|Split|Estimator|Training|DPT count|ASTEROID count|MAE|Masked|Δ|Time shift|CRPS|ΔCRPS|Sample SD|Mean error|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sp,m in product(SPLITS,HEADS):
        arr=[]
        for s in SEEDS:
            items=[]
            for src in SOURCES:
                k=f'{sp}_{src}_{m}_{s}'
                x=np.concatenate([d[k] for d in data if k in d])
                assert len(x)==sum(len(cell(81,t,m,sp,src)) for t in SEEDS)
                items.append(x)
            arr.append(combine(items))
            counts=f'{len(items[0])}|{len(items[1])}'
            result.append(f'|{sp}|{m}|{s}|{counts}|{fmt(arr[-1])}|')
        result.append(f'|{sp}|{m}|mean|{counts}|{fmt(np.mean(arr,0))}|')
    (D/'cross.md').write_text('\n'.join(result)+'\n')

def build():
    entries=list(jobs())
    assert len(entries)==84
    cross()
    intro='Training 42·43·44, evaluation 2026123001. All public completed transitions kept. 32 estimation samples were evaluated on the same histories produced by the frozen DPTFull·ASTEROIDFull. The estimation samples were not used for control. This is the ground-truth error at the end of the first success episode and does not measure rollout performance.'
    lines=['# E123 · per-task verification of success-reward usage','',intro,'',
           'HiddenRoute 256×20×75 is y, DarkPoint 256×20×75 is the goal xy among 18 dimensions, Room10 20×40×100 is the goal xy, and Alchemy 1536×10×2 is the 9-dimensional code of 48 rules. The numbers are tasks×K×H per split. Room10 is a start-point shift on the existing coordinates, and Alchemy is an order shift. Since normalization and dimensions differ, absolute errors are not pooled across tasks.','',
           '[Design](E123/registered.md) · [supplement](E123/extra.md) · [seeds and history sources](E123/probes.md) · [training amount and interim evaluation](E123/training.md) · [paired intervals](E123/paired.md) · [post-hoc cross-check](E123/cross.md) · [design review](../checks/E122-123-design.md)','',
           'Masked is the condition with only the success reward set to 0. Δ is masked−original; the more positive, the smaller the error when the actual success reward was seen. Time shift cyclically shifts the reward sequence by one slot. CRPS is the empirical-distribution score of each coordinate, and lower is better. SD and mean error are the sample standard deviation and the absolute error of the sample mean. OldGaussian is the existing MLP output-layer reference.','']
    titles='MAE|Masked|Δ|Time shift|CRPS|ΔCRPS|SD|Mean error|'
    sub=['# Fixed-history diagnostic per source·training seed',intro,'The time points are just before the first success transition, right after the end of that episode, and 5 episodes later. The last is limited to the traceable group. The count is the number of histories, and the 32 samples are repeats on one history.','',
         '|Task|Split|Estimator|Seed|Source|Time point|Count|'+titles,'|---|---|---|---|---|---|'+'---:|'*9]
    train=['# Training trend with the same budget and fixed evaluation histories','For the three methods of the same task and seed, the shared initial weights and the same training-history hash were checked. Output dimensions and losses differ, and only the final model is judged. The original MAE and CRPS were checked every 500 updates. The means of success cases per history source were combined with equal weight. An evaluation set fixed in advance is used, and there is no early stopping or model selection.','',
           '|Task|Seed|Estimator|Parameters|Training transitions|Updates|Loss|Seconds|ID MAE|ID CRPS|OOD MAE|OOD CRPS|','|---|---|---|'+'---:|'*9]
    paired=['# Paired differences of the success-reward effect','Effect difference = (FM masked−original)−(comparison masked−original). Post-hoc 95% intervals (3000 draws) cross-resampling the 3 training seeds and worlds. Alchemy bundles the 48 rules and resamples in units of orders. Cells without success cases are left as not comparable, and the interval is a descriptive statistic of the remaining cells. Secondary tests not corrected for multiple comparisons.','',
      '|Task|Split|Contrast|Δ difference|Interval|Per-seed difference (42,43,44)|','|---|---|---|---:|---|---|']
    winners=[]
    verdicts=[]
    for e,task in TASK.items():
        for s,m in product(SEEDS,HEADS[:-1]):
            info,rows=training(e,s,m)
            for it in (500,1000,1500,2000):
                v=rows[it//100-1]
                vals=[combine([cell(e,s,m,sp,h,1,it) for h in SOURCES])[[0,4]] for sp in SPLITS]
                train.append(f"|{task}|{s}|{m}|{info['n_params']}|{info['n_steps']}|{it}|{v['train/loss']:.6g}|{v['train/seconds']:.2f}|{fmt(np.concatenate(vals))}|")
        for sp in SPLITS:
            lines+=['### '+task+' · '+sp,'','|Estimator|Success histories|'+titles,'|---|'+'---:|'*9]
            values={}
            for m in HEADS:
                xs=cells(e,m,sp)
                counts=[len(x) for x in xs]
                u=combine(xs)
                values[m]=u
                lines.append(f'|{m}|{sum(counts)}|{fmt(u)}|')
                for phase,label in enumerate(('just before','right after','5 episodes later')):
                    for (s,src),x in zip(product(SEEDS,SOURCES),cells(e,m,sp,phase)):
                        sub.append(f'|{task}|{sp}|{m}|{s}|{src}|{label}|{len(x)}|{fmt(combine([x]))}|')
            lines+=['']
            ok=min(counts)>=10
            for other in ('Gaussian','GMM4'):
                diff=values['FM']-values[other]
                lo,hi=paired_interval(e,sp,other)
                by=[]
                for s in SEEDS:
                    a,b=[combine([cell(e,s,m,sp,h) for h in SOURCES]) for m in ('FM',other)]
                    by.append(a[2]-b[2])
                paired.append(f'|{task}|{sp}|FM−{other}|{diff[2]:+.5f}|[{lo:+.5f},{hi:+.5f}]|{sign(by)}|')
                ok &= diff[2]>0 and diff[0]<0 and min(by)>0
            if sp=='OOD':
                if ok:winners.append(e)
                status='too few success cases' if min(counts)<10 else 'candidate' if ok else 'condition not met'
                verdicts.append(task+' '+status)
    verdict='multi-task candidate' if 81 in winners and len(winners)>=3 else 'multi-task candidate criterion not met'
    lines[3:3]=['',f'**Original verdict {verdict}** · '+', '.join(verdicts)+'.','',
                 'HiddenRoute DPT seed 43 has 0 successes on both splits. HiddenRoute in the tables is read only as the descriptive mean of the 5 measurable cells. Missing values are not replaced with a score of 0. The other tables also weight the same seed·source cells uniformly.']
    lines+=['Masking and time shift can be out of distribution. Position·termination and other cues remain. This is a conditional diagnostic that selects only histories of policies that succeeded. In the W&B diagnostic, compare mae, mask_delta, crps under phase=1, OOD/DPTFull and OOD/ASTEROIDFull. For train, train/updates and train/loss.']
    for name,body in [('training',train),('probes',sub),('paired',paired)]:
        (D/(name+'.md')).write_text('\n'.join(body)+'\n')
    from reward_followup import main as followup
    followup()
    lines.append('[Post-hoc analysis · tracking the same histories from before the first success to 5 episodes later](E123/followup.md)')
    files=list((ROOT/'models/E123').glob('s*/*'))+list(D.glob('cross_*.npz'))+[D/'extra.md',D/'posthoc.md',PLAN]
    files+=[REPO/'studies/families'/name for name in ('reward_transfer.py','reward_fit.py','reward_probe.py','reward_probe_report.py','reward_cross.py','reward_followup.py','prefix_run.py','prefix_world.py','prefix_model.py')]
    write(D/'sources.json',sha256={str(p.relative_to(REPO)):digest(p) for p in files})
    report('E123',lines,verdict,[path(e,s,m,sp) for e,s,m,sp in product(TASK,SEEDS,HEADS,SPLITS)],lambda:entries)
    draft = D/'draft.md'
    text = draft.read_text().replace('E123, train,', 'E123, job_type=diagnostic or train,')
    for meta,_ in entries:
        text = text.replace(f"[{meta['name']}]", f"[{meta['name']} · {meta['job_type']}]", 1)
    draft.write_text(text)
if __name__=='__main__' and len(sys.argv)==1:build()
