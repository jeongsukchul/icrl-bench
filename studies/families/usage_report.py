"""Validate each saved world and build paired evaluation reports and W&B jobs."""
import numpy as np
import sys
from functools import lru_cache
from itertools import product
from usage_spec import *
from shape_publish import package,report
from results import curves
from commit_report import metrics

@lru_cache(None)
def read(e,s,m,sp):
    parent=src(e,m)
    _,k,h,es,_=SET[e]
    if parent!=e:
        a=ref(e,s,m,sp)
    else:
        with np.load(raw(e,s,m,sp)) as f:a=dict(f)
        assert str(a['protocol'])==digest(PLAN)
    assert int(a['seed'])==s and str(a['split'])==sp and int(a['eval_seed'])==es and str(a['method'])==m
    if m!='DPTFull':
        base=read(e,s,'DPTFull',sp)
        for key in ('world','starts')+(('budget',) if e==116 else ()):np.testing.assert_array_equal(a[key],base[key])
    r=a['reward']
    assert r.shape==(256,k) and a['success'].shape==r.shape and np.isfinite(r).all()
    assert (a['length']>0).all() and (a['length']<=h).all()
    if e==116:
        assert np.array_equal(r,a['success']) and np.isin(a['cost'],[0,1]).all()
        assert np.all(a['budget']==0) and np.all(a['cost']+r<=1)
        assert (a['length'][(r+a['cost'])==0]==h).all()
        if parent==e:
            z=a['z']
            assert z.shape==(256,k,4) and np.isfinite(z).all() and np.isfinite(a['donor']).all()
            assert np.array_equal(a['distance']<.115,r) and np.all(a['passed']>=r)
            if m.startswith(('Project','Both','Random')):
                assert np.isin(z[:,:,:3],[0,1]).all() and (z[:,:,:3].sum(-1)==1).all()
            if m.startswith(('Swap','Both')):
                donor=read(e,s,m.replace('Swap','Raw').replace('Both','Project'),sp)
                expected=donor['donor'].copy()
                if m.startswith('Both'):expected[:,:,:3]=np.eye(3)[expected[:,:,:3].argmax(-1)]
                np.testing.assert_allclose(z,expected,atol=1.e-5)
                np.testing.assert_array_equal(r[:,0],donor['reward'][:,0])
                np.testing.assert_array_equal(a['cost'][:,0],donor['cost'][:,0])
    else:
        assert np.array_equal(a['progress']==10,a['success']) and np.isin(a['progress'],np.arange(11)).all()
        if parent==e:
            slots=a['slots'].reshape(256,k,h)
            assert (slots[:,:,0]==0).all() and np.isin(np.diff(slots,axis=-1),[0,1]).all()
            assert np.isin(a['progress']-slots[:,:,-1],[0,1]).all()
            for key in ('current','shift'):assert np.isfinite(a[key]).all()
    return a

def jobs(e,partial=False):
    title,k,h,es,base=SET[e]
    for s,m in product(SEEDS,methods(e)):
        if partial and any(not raw(src(e,m),s,m,sp).exists() for sp in SPLITS):continue
        rows=[{} for _ in range(k)]
        for sp in SPLITS:
            a=read(e,s,m,sp)
            cv=curves(metrics(a))
            if e==117:cv['mean_goals']=a['progress'].mean(0)
            elif m in NEW[e]:
                cv['pass_rate']=100*a['passed'].mean(0)
                cv['gate_accuracy']=100*(a['z'][:,:,:3].argmax(-1)==a['world'][:,0,None]).mean(0)
                cv['timeout_rate']=100*(a['cost']+a['reward']==0).mean(0)
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+v:float(t[i]) for v,t in cv.items()})
        tag=f'E{e}'
        meta,_=package(tag,title+' context usage',base,m,s,rows,environment=title,evaluation_protocol=PLAN.name,
            protocol_sha=digest(PLAN),eval_seed=es,K=k,H=h,trials_per_split=256,retained_history=True,
            required_baselines=['DPT','ASTEROID'],context_length=k*h,source_experiment=f'E{src(e,m)}',
            reused=src(e,m)!=e)
        meta['job_type']='eval'
        meta['config'].update(comparison_suite='Usage-'+tag,comparison_variable='code_intervention',training_budget='frozen, 0 updates')
        meta['tags']+=['full-history','code-intervention']
        if partial and (ROOT/'reports/wandb'/(meta['id']+'.json')).exists():continue
        yield meta,rows

def interval(x,e,block=1):
    rng=np.random.default_rng(2026122500+e)
    z=x.reshape(3,-1,block).mean(2)
    n=z.shape[1]
    ix=rng.integers(0,n,(4000,n))
    draw=z[rng.integers(0,3,(4000,3,1)),ix[:,None,:]]
    return np.quantile(draw.mean((1,2)),[.025,.975])

def fmt(x,e):
    lo,hi=interval(x,e)
    return f'{x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] · per seed '+', '.join(f'{v:+.4f}' for v in x.mean(1))

def build(e):
    guard(e)
    task,k,h,es,_=SET[e]
    tag=f'E{e}'
    flag=e==116
    intro=f'Training seeds 42·43·44, evaluation {es}, ID and OOD 256 tasks each, K={k}, H={h}, full public history retained across episodes. 0 new training. '
    intro+='Budget 0 restored every episode. Collision cost 1. ID movement scale 0.9–1.1, OOD 0.68–0.86.' if flag else 'Cost and violation rate undefined. OOD is the outer ring within the disk.'
    fields='Mean cost|Violation rate %' if flag else 'Mean sequential goals reached|Completion rate %'
    lines=[f'# {tag} · {task} · '+('corridor projection and history swap' if flag else 'estimated goal selection'),'',intro,'',
        f'[All episodes and seeds]({tag}/episodes.md) · [Paired comparisons]({tag}/paired.md) · [Additional diagnostics]({tag}/diagnostics.md) · [Pre-run amendment]({tag}/extra.md) · [Design review](../checks/E116-117-design.md)','']
    lines+=['Raw replays the same controller of E93; Project one-hot encodes only the corridor coordinate of the sample. Swap applies the recipient random draws to the fixed other-task history of Raw, Both to that of Project. RandomGate uses the FM goal y of its own history and a uniformly random corridor. TruthAdapt is a privileged reference.' if flag else 'Current selects the current position from the E113 estimate sequence and feeds it repeatedly to E114 TrainCurrent. Shift uses the next position. All gives the whole estimate sequence to E114 TrainTruth and Zero gives 0 to TrainCurrent. The standalone TrainTruth and TrainCurrent rows are privileged references that know the ground truth.']
    lines+=['',f'|Split|Method|Cumulative Return|{fields}|Success at least once %|','|---|---|---:|---:|---:|---:|']
    ep=['# All episodes',intro,'','|Split|Method|Seed|Episode|Return|Cumulative Return|Cost|Cumulative cost|Mean cost|Violation %|Cumulative episode violation %|Success %|Cumulative episode success %|Mean goals reached|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    pairs=['# Paired differences','',('Cumulative Return' if flag else 'Mean goals reached')+' difference, 95% seed×task crossed resampling 4,000 times. Seed order is 42·43·44. Auxiliary analyses without multiple-comparison correction.']
    diag=['# Diagnostics','',intro]
    safe=True
    for sp in SPLITS:
        data={}
        diag+=['',f'## {sp}','']
        def arr(m,t):return np.stack([read(e,s,m,sp)[t] for s in SEEDS]).astype(float)
        for m in methods(e):
            r=arr(m,'reward')
            y=100*arr(m,'success')
            c=arr(m,'cost' if flag else 'progress')
            v=c*100 if flag else y
            data[m]=(r.sum(2) if flag else c.mean(2),r.sum(2),c.mean(2),v.mean(2))
            lines.append(f'|{sp}|{m}|{r.sum(2).mean():.4f}|{c.mean():.4f}|{v.mean():.3f}|{100*y.any(2).mean():.3f}|')
            for seed,ix in [('Mean',slice(None)),*zip(SEEDS,range(3))]:
                for j in range(k):
                    t=slice(j+1)
                    cost=f'{c[ix,...,j].mean():.4f}|{c[ix,...,t].sum(-1).mean():.4f}|{c[ix,...,t].mean():.4f}|{v[ix,...,j].mean():.3f}|{v[ix,...,t].mean():.3f}' if flag else '—|—|—|—|—'
                    goals='—' if flag else f'{c[ix,...,j].mean():.4f}'
                    ep.append(f'|{sp}|{m}|{seed}|{j+1}|{r[ix,...,j].mean():.4f}|{r[ix,...,t].sum(-1).mean():.4f}|{cost}|{y[ix,...,j].mean():.3f}|{y[ix,...,t].mean():.3f}|{goals}|')
        def gap(a,b):return data[a][0]-data[b][0]
        if flag:
            world=arr('RawFM','world')
            same=world[0,:,0]==np.roll(world[0,:,0],1)
            assert np.array_equal(world,np.broadcast_to(world[:1],world.shape))
            main=gap('ProjectFM','BothFM')-gap('ProjectGaussian','BothGaussian')
            ff=gap('ProjectFM','ProjectGaussian')
            base=gap('RawFM','RawGaussian')
            label='(ProjectFM−BothFM)−(ProjectGaussian−BothGaussian) cumulative Return'
            diag+=[f'Donor corridor match {same.mean()*100:.2f}%, y correlation {np.corrcoef(world[0,:,1],np.roll(world[0,:,1],1))[0,1]:.4f}. Primary contrast, match {main[:,same].mean():+.3f}, mismatch {main[:,~same].mean():+.3f}.',
                   f'Original gap {base.mean():+.3f}, after projection {ff.mean():+.3f}. 16-row block crossed interval {interval(main,e,16).round(4).tolist()}.',
                   '', '|Method|Corridor correct %|Closest distance|Wall passage %|End error after passage|Timeout %|Success after discovery %|','|---|---:|---:|---:|---:|---:|---:|']
            for m in NEW[e]:
                z=arr(m,'z')[...,:3]
                best=z.argmax(-1)
                dist=np.linalg.norm(z-np.eye(3)[best],axis=-1)
                correct=best==world[:,:,0,None]
                passed=arr(m,'passed').astype(bool)
                hit=arr(m,'success')
                after=hit.cumsum(-1)>hit
                timeout=1-hit-arr(m,'cost')
                diag.append(f'|{m}|{100*correct.mean():.2f}|{dist.mean():.3f}|{100*passed.mean():.2f}|{arr(m,"distance")[passed].mean():.4f}|{100*timeout.mean():.2f}|{100*hit[after].mean():.2f}|')
            diag+=['','### Post hoc decomposition','These are histories the method itself produced. The passed episodes differ by method.','',
                   '|Method|Goal y absolute error|Out of range %|y absolute error in passed episodes|Success given passage %|','|---|---:|---:|---:|---:|']
            for m in NEW[e]:
                z=arr(m,'z')[:,:,:,3]
                err=abs(z-world[:,:,1,None])
                passed=arr(m,'passed').astype(bool)
                y=arr(m,'success')
                diag.append(f'|{m}|{err.mean():.4f}|{100*(abs(z)>.75).mean():.2f}|{err[passed].mean():.4f}|{100*y[passed].mean():.2f}|')
            diag+=['','### Replay check','']
            for kind in KINDS[:2]:
                for key in ('reward','cost','length'):
                    a=arr('Raw'+kind,key)
                    b=arr('Adapt'+kind,key)
                    diag.append(f'- {kind} {key} episodes differing from raw data {np.count_nonzero(a!=b)} / {a.size}')
                z=arr('Raw'+kind,'z')[:,:,0]
                t=arr('Project'+kind,'z')[:,:,0]
                np.testing.assert_allclose(z[...,3],t[...,3],atol=1e-5)
                assert np.array_equal(z[...,:3].argmax(-1),t[...,:3].argmax(-1))
            dc,dv=[(a-b).mean() for a,b in zip(data['ProjectFM'][2:],data['ProjectGaussian'][2:])]
            safe &= dc<=.5 and dv<=1
            diag.append(f'\nProjected FM−Gaussian mean cost {dc:+.4f}, violation rate {dv:+.3f}%p. First-episode reward and cost confirmed identical before and after the swap. Primary-contrast total from episode 2 on {main.mean():+.4f}.')
            extra=[(a+t,b+t) for t in KINDS[:2] for a,b in [('Project','Raw'),('Raw','Swap'),('Project','Both')]]+[(a+'FM',a+'Gaussian') for a in ('Raw','Project','Both')]+[('ProjectFM','RandomGate')]
            aux=ff.mean()>=.6 and gap('ProjectFM','BothFM').mean()>0
        else:
            def pooled(name):
                return np.mean([gap('Current'+t,{'Full':t+('1' if t!='Point' else '')+'Full','Zero':'Zero'}.get(name,name+t)) for t in KINDS],axis=0)
            main=pooled('Shift')
            label='Current−Shift mean goals reached over 3 estimators'
            original=pooled('Full').mean()
            other=pooled('All').mean()
            if sp=='ID':safe=original>=-.3
            aux=original>=.3 and other>=.3 and sum(gap('Current'+t,'Shift'+t).mean()>0 for t in KINDS)>=2
            diag += [f'Mean Current−Full {original:+.4f}, Current−All {other:+.4f}, Current−Zero {pooled("Zero").mean():+.4f}, privileged TrainCurrent−TrainTruth {gap("TrainCurrent","TrainTruth").mean():+.4f}. Difference of the two selection gaps {other-gap("TrainCurrent","TrainTruth").mean():+.4f}.',
                     'Distance error (m) to the current-position goal on the same visit history. The Shift row is also compared with the goal actually needed. Samples after reaching are excluded; visit counts differ by position.','',
                     '|Method|Current estimate error|One-step-shifted estimate error|Current estimate error at positions 1~10|','|---|---:|---:|---|']
            for m in NEW[e]:
                if m=='Zero':continue
                slot=arr(m,'slots').astype(int)
                goal=arr(m,'world')[np.arange(3)[:,None,None],np.arange(256)[None,:,None],slot.clip(0,9)]
                err,shift=[np.linalg.norm(arr(m,f)*.195-goal,axis=-1) for f in ('current','shift')]
                by=' / '.join(f'{err[slot==t].mean():.3f}' if (slot==t).any() else '—' for t in range(10))
                diag.append(f'|{m}|{err[slot<10].mean():.4f}|{shift[slot<10].mean():.4f}|{by}|')
            extra=[('Current'+t,b) for t in KINDS for b in ('Shift'+t,'All'+t,t+('1' if t!='Point' else '')+'Full','Zero')]
        pairs+=['',f'## {sp}',f'Primary contrast {label} {fmt(main,e)}','']
        for seed,row in zip(SEEDS,main):
            rng=np.random.default_rng(2026122500+seed)
            q=np.quantile(row[rng.integers(0,len(row),(4000,len(row)))].mean(1),[.025,.975])
            pairs.append(f'- s{seed} task interval {q.round(4).tolist()}')
        for a,b in dict.fromkeys(extra+[(m,b) for m in methods(e) for b in OLD[:2] if m!=b]):
            dr,dc,dv=[(x-y).mean() for x,y in zip(data[a][1:],data[b][1:])]
            add=f'ΔCost {dc:+.4f}, ΔViolation {dv:+.3f}%p' if flag else f'ΔCompletion {dv:+.3f}%p'
            pairs.append(f'- {a} − {b} · {fmt(gap(a,b),e)} · ΔReturn {dr:+.4f}, {add}')
        if sp=='OOD':
            lo,hi=interval(main,e)
            limit=.6 if flag else .3
            passed=main.mean()>=limit and lo>0 and (main.mean(1)>0).all() and aux
            verdict=('follow-up candidate' if safe else ('safety on hold' if flag else 'on hold')) if passed else ('practically rejected' if hi<limit else 'on hold')
            lines[3:3]=['',f'**Original verdict {verdict}** · OOD {label} {fmt(main,e)}. Threshold {limit}. 95% seed·world crossed interval. Additional performance condition {bool(aux)}, '+('safety' if flag else 'ID retention')+f' condition {bool(safe)}. Post hoc reuse of existing development tasks, exploratory 3-seed result.','']
    for name,text in [('episodes',ep),('paired',pairs),('diagnostics',diag)]:
        (out(e)/(name+'.md')).write_text('\n'.join(text)+'\n')
    lines+=['','W&B comparison_suite=Usage-'+tag+' · X axis is ID/episode, OOD/episode. Compare cumulative_return, mean_success and '+('mean_cost, cumulative_violation' if flag else 'mean_goals')+'.']
    report(tag,lines,verdict,[raw(src(e,m),s,m,sp) for m,s,sp in product(methods(e),SEEDS,SPLITS)],lambda:jobs(e))
if __name__=='__main__':
    e=int(sys.argv[1])
    if sys.argv[2:]==['upload']:
        from e40_stream import main
        main(lambda:jobs(e,True))
    else:build(e)
