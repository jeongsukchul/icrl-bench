"""Verify E124 paired arrays and original criteria. No simulated behavior from estimates."""
from context_jobs import jobs,LINK
from context_spec import *
import json,sys
import numpy as np
from functools import lru_cache
from reward_transfer import PLAN as OLD
from shape_publish import report
D=out(E)
AST='ASTEROIDFull'
def fmt(xs):
    return '|'.join('—' if not np.isfinite(x) else f'{x:.4f}' for x in xs)
def path(e,s,v,h,sp):return raw(E,s,name(e,v,h),sp)

@lru_cache(None)
def get(e,s,v,h,sp):
    with np.load(path(e,s,v,h,sp)) as f:
        a=dict(f)
    assert a['protocol']==digest(PLAN) and a['eval_seed']==ES and a['method']==name(e,v,h)
    assert a['task']==e and a['seed']==s and a['split']==sp
    assert np.isfinite(a['oracle_error']).all() and a['oracle_error'].shape==(256,)
    for src in SOURCES:
        tag=src+'_'
        indices=a[tag+'index']
        reward=a[tag+'reward']
        assert reward.shape==(256,20)
        np.testing.assert_equal(indices,np.flatnonzero((reward>0).any(1)))
        y=a[tag+'goal']
        world=a[tag+'worlds'][indices]
        np.testing.assert_allclose(y,world[:,1:2] if e==81 else world[:,0,:]/1.5,atol=1e-6)
        np.testing.assert_array_equal(a[tag+'first_episode'],(reward[indices]>0).argmax(axis=1))
        cumulative=a[tag+'length'][indices].cumsum(1)
        for k,delta in [(1,0),(2,5)]:
            end=cumulative[np.arange(len(y)),np.minimum(a[tag+'first_episode']+delta,19)]
            np.testing.assert_array_equal(a[tag+'lengths'][:,k],end)
        assert np.all(a[tag+'lengths'][:,0]<a[tag+'lengths'][:,1])
        np.testing.assert_equal(a[tag+'valid_late'],a[tag+'first_episode']+5<20)
        for k in range(3):
            vals=a[tag+'stats'+str(k)]
            draws=a[tag+'draws'+str(k)]
            assert draws.shape==(len(y),2,32,y.shape[1]) and np.isfinite(vals).all()
            if k==0:np.testing.assert_array_equal(draws[:,0],draws[:,1])
            if k==1:np.testing.assert_allclose(vals,a[tag+'step2000'])
            if len(y):
                err=np.abs(draws-y[:,None,None,:]).mean((2,3))
                np.testing.assert_allclose(err,vals[:,:2],atol=2e-6)
                np.testing.assert_allclose(err[:,1]-err[:,0],vals[:,2],atol=2e-6)
                x=draws[0].astype(float)
                crps=err[0]-.5*np.abs(x[:,None]-x[:,:,None]).mean((1,2,3))
                np.testing.assert_allclose(crps,vals[0,3:5],atol=2e-6)
                np.testing.assert_allclose(draws[:,0].std(1).mean(-1),vals[:,5],atol=2e-6)
                np.testing.assert_allclose(np.abs(draws[:,0].mean(1)-y).mean(1),vals[:,6],atol=2e-6)
                if h=='MSE':assert vals[:,5].max()<1e-5
        if (v,h)!=('Full','Gaussian'):
            b=get(e,s,'Full','Gaussian',sp)
            for col in ('goal','index','worlds','reward','length','first_episode','lengths','prefix_hash','valid_late'):
                np.testing.assert_equal(a[tag+col],b[tag+col])
        if s!=42 or src!=SOURCES[0]:
            b=a if s==42 else get(e,42,'Full','Gaussian',sp)
            np.testing.assert_equal(a[tag+'worlds'],b[SOURCES[0]+'_worlds'])
    return a

def cell(e,s,v,h,sp,source=AST,phase=1,matched=False,step=None):
    a=get(e,s,v,h,sp)
    rows=a[source+('_step'+str(step) if step else '_stats'+str(phase))]
    if matched or phase==2:rows=rows[a[source+'_valid_late']]
    mu={k:x for k,x in zip(a['columns'],rows.mean(0))} if len(rows) else {}
    return len(rows),mu

def avg(e,v,h,sp,source=AST,phase=1,matched=False,step=None):
    cells=[cell(e,s,v,h,sp,source,phase,matched,step) for s in SEEDS]
    available=[u for n,u in cells if n]
    keys=('mae','mask_delta','crps','mu_mae','sd','coverage90','gate_acc','decoded_mean_mae')
    return [n for n,_ in cells],[np.mean([r[k] for r in available]) if available and k in available[0] else np.nan for k in keys]

def compare(e,a,b,sp,source=AST):
    w=np.random.default_rng(2026123124).multinomial(256,np.ones(256)/256,3000)
    diffs=[];sizes=[];boots=[]
    for s in SEEDS:
        left,right=[get(e,s,v,h,sp) for v,h in (a,b)]
        ix=left[source+'_index']
        diff=left[source+'_stats1'][:,0]-right[source+'_stats1'][:,0]
        sizes.append(len(ix))
        diffs.append(diff.mean() if len(ix) else np.nan)
        if len(ix):
            weights=w[:,ix]
            boots.append((weights@diff)/np.where(weights.sum(1),weights.sum(1),np.nan))
    ci=np.nanquantile(np.mean(boots,0),[.025,.975]) if boots else [np.nan]*2
    return sizes,np.array(diffs),ci

def decision():
    a=('Full','Gaussian'); b=('Scalar','Gaussian')
    sizes,ds,ci=compare(81,a,b,'OOD')
    x,y=[avg(81,*arm,'OOD')[1] for arm in (a,b)]
    ok=min(sizes)>=10 and ds.mean()>=.05 and np.all(ds>0) and x[2]>y[2] and x[6]-y[6]<=.05
    verdict='representation candidate' if ok else ('practical improvement rejected' if min(sizes)>=10 and ci[1]<.05 else 'on hold')
    text=(f"**Original verdict {verdict}** · HiddenRoute OOD ASTEROIDFull, Full Gaussian−Scalar Gaussian sample MAE {ds.mean():+.4f} "
          f"[{ci[0]:+.4f}, {ci[1]:+.4f}]. By seed {', '.join(f'{x:+.4f}' for x in ds)}. "
          f"CRPS {x[2]:.4f} → {y[2]:.4f}, corridor accuracy {x[6]:.2%} → {y[6]:.2%}.")
    return verdict,text

def diagnostics():
    lines=['# E124 · Change just before and just after success', '',
           'Each cell is the simple mean of the per-seed means over 3 training seeds. Seeds without a success history are excluded and n is listed separately. The sample MAE of the goal is shown. Reward masking is the result of setting only the success reward in the history at the end of the first success episode to 0. Observations and terminations were kept. Δ is masked − just after. Just before the first success is before the full success transition is received. Lower CRPS is also better.',
           '', 'For post hoc explanation, the masked CRPS and per-seed Δ are shown alongside. Corridor accuracy is computed only on HiddenRoute. G is a point estimate that repeats the same value, so the coverage of the distribution is not evaluated.','']
    for e,sp,source in itertools.product(TASK,SPLITS,reversed(SOURCES)):
        lines.extend([f'## {TASK[e]} · {sp} · {source}', '',
          '|Representation|Method|n (42/43/44)|Just before|Just after|Masked|Δ|Δ42|Δ43|Δ44|Just-after CRPS|Masked CRPS|Corridor accuracy|','|'+'---|'*13])
        for v,h in arms(e):
            n,after=avg(e,v,h,sp,source)
            pre=avg(e,v,h,sp,source,0)[1][0]
            by=[cell(e,s,v,h,sp,source)[1] for s in SEEDS]
            delta=[r.get('mask_delta',np.nan) for r in by]
            masked=lambda key:np.mean([r[key] for r in by if r]) if any(n) else np.nan
            row=[pre,after[0],masked('masked'),after[1],*delta,after[2],masked('masked_crps'),after[6]]
            lines.append(f"|{v}|{h}|{'/'.join(map(str,n))}|{fmt(row)}|")
        lines.append('')
    lines+=['## Optimization record','','Gradient clipping rate over the last 100 updates; the models reused from E123 did not record this item. Training losses have different units and are not compared directly.','',
            '|Task|Representation|Method|42|43|44|','|'+'---|'*6]
    for e in TASK:
        for v,h in arms(e):
            rates=[json.loads(file(e,s,v,h).with_suffix('.json').read_text())['rows'][-1].get('train/clip_fraction',np.nan) for s in SEEDS]
            lines.append(f"|{TASK[e]}|{v}|{h}|{fmt(rates)}|")
    (D/'response.md').write_text('\n'.join(lines)+'\n')

def build():
    guard()
    verdict,main=decision()
    diagnostics()
    lines=['# E124 · Context representation and training loss','',main,'',
           'Evaluation 2026123124, training 42·43·44. For each task, 256 worlds each for ID and OOD, K20 H75, all public transitions kept between episodes. The success histories of the frozen ASTEROIDFull were used for the primary analysis and DPTFull as secondary. 32 samples per history, equally weighted after per-seed means. n in the tables is the number of success histories (seeds 42/43/44). Empty sources were not replaced with a score of 0. No estimator was used to choose actions, so there are no rollout scores.','',
           'Lower is better for the sample MAE and CRPS of the goal just after the first success episode. Δ is the MAE increase when the success reward is erased to 0. Termination and position remain, and the input may be out of distribution. Mean MAE is the error of the mean of the estimated samples, SD is the spread, and coverage is the fraction for which the true coordinate lies inside the empirical central 90% interval. Deterministic MSE repeats the same point. Corridor is per-sample accuracy; Mixed uses argmax. z-mean reconstruction is the error of reconstructing the mean of the Teacher samples.','',
           'Full is corridor one-hot+y, or goal xy + xy of 8 hazards. Goal is the goal only, Scalar is corridor center+y, Gain is Full+scale, and Two/Four include the first 2/4 stored hazards. For Teacher, a training-only decoder was attached to the BC latent 8 of HiddenRoute and the existing latent 32 of DarkPoint. A Full Gaussian, B Goal Gaussian, C Mixed (16-bin CE per corridor or hazard coordinate plus goal NLL), D Beta05·Beta10, E Full FM, F Goal FM, G Full MSE.','',
           '[Design](E124/registered.md) · [Success reward contrast](E124/response.md) · [Seeds and time points](E124/seeds.md) · [5-episode follow-up](E124/followup.md) · [Paired comparison](E124/paired.md) · [Training and reconstruction](E124/training.md) · [Prior review](../checks/E124-context-design.md)','']
    seedlines=['# Metrics by seed and history','', '|Task|Split|History|Representation|Method|Seed|Time point|n|Sample MAE|Δ|CRPS|Mean MAE|SD|Coverage|Corridor|z-mean reconstruction|','|---|'*16]
    seedlines[-1]='|'+'---|'*16
    seedlines[1]='\nTime point 0 is just before the first success transition, 1 is the end of the first success episode, 2 is 5 episodes later. Δ is masked MAE − original MAE.\n'
    follow=['# Same cohort with 5 episodes remaining after the first success','', 'MAE by time point. After 5 episodes, additional success cues are also included.','',
            '|Task|Split|History|Representation|Method|n|Just before|Just after|5 episodes later|','|'+'---|'*9]
    pairs=['# Paired differences just after the first success','', 'Left − right sample MAE. Positive means the right side is better. 95% interval from 3000 resamples at the level of identical worlds with the three seeds fixed. When a source is missing, only the observed seeds are used; secondary contrasts are not corrected for multiple testing.','',
           '|Task|Split|History|Left|Right|42|43|44|Mean|Lower|Upper|','|'+'---|'*11]
    train=['# Training and reconstruction diagnostics','', 'Training split, same sample composition per seed. Each estimator uses batch 64 and 2000 updates. A/E and Full GMM4 are reused from E123. All intermediate MAEs were checked on OOD ASTEROIDFull and were not used for model selection. Reconstruction of the original z was computed on all evaluation worlds.','',
           '|Task|Split|Seed|True z reconstruction MAE|Decoder|','|'+'---|'*5]
    for e,sp,s in itertools.product(TASK,SPLITS,SEEDS):
        err=get(e,s,'Teacher','FM',sp)['oracle_error'].mean()
        train.append(f"|{TASK[e]}|{sp}|{s}|{err:.5f}|{'on hold' if err>=.05 else 'pass'}|")
    train+=['','|Task|Representation|Method|Seed|Parameters|500|1000|1500|2000|','|'+'---|'*9]
    for e in TASK:
        for v,h in arms(e):
            for s in SEEDS:
                p=file(e,s,v,h)
                meta=json.loads(p.with_suffix('.input.json').read_text())
                a=json.loads(file(e,s,'Full','Gaussian').with_suffix('.input.json').read_text())
                assert meta['sha256']==a['sha256'] and meta['targets']==DIMS[e][v]
                if v=='Full':assert meta['shared_init']==a['shared_init']
                for i in (500,1000,1500,2000):
                    fp=file(e,s,v,h,i); info=json.loads(fp.with_suffix('.json').read_text())
                    assert digest(fp)==info['sha'] and info['rows'][-1]['train/updates']==i
                    assert info['protocol']==digest(OLD if v=='Full' and h in HEADS else PLAN)
                steps=[cell(e,s,v,h,'OOD',step=k)[1].get('mae',np.nan) for k in (500,1000,1500,2000)]
                train.append(f"|{TASK[e]}|{v}|{h}|{s}|{meta['n_params']}|{fmt(steps)}|")
    for source,e,sp in itertools.product(reversed(SOURCES),TASK,SPLITS):
        lines+=[f'## {TASK[e]} · {sp} · {source}','',
                '|Representation|Method|n|Sample MAE|Δ|CRPS|Mean MAE|SD|Coverage|Corridor|z-mean reconstruction|','|'+'---|'*11]
        for v,h in arms(e):
            n,a=avg(e,v,h,sp,source)
            if h=='MSE':a[5]=np.nan
            counts='/'.join(map(str,n))
            lines.append(f'|{v}|{h}|{counts}|{fmt(a)}|')
            for s,i in itertools.product(SEEDS,range(3)):
                size,r=cell(e,s,v,h,sp,source,i)
                metrics=fmt([r.get(k,np.nan) for k in ('mae','mask_delta','crps','mu_mae','sd','coverage90','gate_acc','decoded_mean_mae')])
                if h=='MSE':metrics='|'.join(metrics.split('|')[:5]+['—']+metrics.split('|')[6:])
                seedlines.append(f'|{TASK[e]}|{sp}|{source}|{v}|{h}|{s}|{i}|{size}|{metrics}|')
            track=[avg(e,v,h,sp,source,i,True) for i in range(3)]
            follow.append(f"|{TASK[e]}|{sp}|{source}|{v}|{h}|{'/'.join(map(str,track[0][0]))}|{fmt([x[1][0] for x in track])}|")
        lines.append('')
        contrasts=[(('Full','Gaussian'),b) for b in arms(e)[1:]]
        contrasts+=[((v,'Gaussian'),(v,'FM')) for v in DIMS[e] if v!='Full']
        for a,b in contrasts:
            _,ds,ci=compare(e,a,b,sp,source)
            pairs.append(f"|{TASK[e]}|{sp}|{source}|{' '.join(a)}|{' '.join(b)}|{fmt([*ds,np.nanmean(ds),*ci])}|")
    for tag,body in [('training',train),('seeds',seedlines),('paired',pairs),('followup',follow)]:
        (D/(tag+'.md')).write_text('\n'.join(body)+'\n')
    lines+=['In W&B, compare OOD/ASTEROIDFull/mae, mask_delta and crps with config.experiment_id=E124, job_type=diagnostic, phase=1. Check train/updates and train/loss of train per method. The three Full trainings reused from E123 are checked under config.experiment_id=E123.']
    paths=[path(e,s,v,h,sp) for e,s,sp in itertools.product(TASK,SEEDS,SPLITS) for v,h in arms(e)]
    assert len(set(paths))==228
    entries=list(jobs())
    assert len(entries)==219
    # Mark the registered decoder check in each affected table.
    parts=iter(lines)
    blocked={sp for sp in SPLITS if any(get(80,s,'Teacher','FM',sp)['oracle_error'].mean()>=.05 for s in SEEDS)}
    in_block=False
    for i,line in enumerate(parts):
        if line.startswith('## '):
            in_block=any(line.startswith(f'## DarkPoint · {sp} ·') for sp in blocked)
        if in_block and line.startswith('|Teacher|'):
            lines[i]=line.replace('|Teacher|','|Teacher (decoding on hold)|',1)
    for tag in ('seeds','paired','followup','training'):
        fp=D/(tag+'.md')
        data=fp.read_text()
        if blocked:
            data=data.replace('\n','\n\nThe DarkPoint Teacher condition is on hold for decoding in the splits ('+'·'.join(sorted(blocked))+') that exceeded the true z reconstruction baseline.\n',1)
        fp.write_text(data)
    report('E124',lines,verdict,paths,lambda:entries)
    text=(D/'draft.md').read_text().replace('E124, train,','E124, diagnostic or train,')
    for m,_ in entries:
        text=text.replace(f"[{m['name']}]",f"[{m['name']} · {m['job_type']}]",1)
    (D/'draft.md').write_text(text)
if __name__=='__main__':build()
