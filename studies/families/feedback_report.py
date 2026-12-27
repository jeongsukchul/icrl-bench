"""Paired comparison with the original, frozen evaluation arrays."""
import sys
from functools import lru_cache
import numpy as np
from feedback_spec import *
from control_report import contrast,decision
from commit_report import metrics
from results import curves,csvout
from shape_publish import package,report

@lru_cache(maxsize=144)
def load(i,s,m,sp):
    e=ENV[i]
    f=path(i,s,m,sp)
    if m in REUSE:
        hashes=json.loads((out(PARENTS[i])/'check.json').read_text())['sha256']
        assert hashes[f.name]==digest(f)
    with np.load(f) as data:
        d=dict(data)
    if m not in REUSE:
        assert str(d['protocol'])==digest(SPEC)
        assert str(d['method'])==m
    assert (int(d['seed']),str(d['split']),int(d['eval_seed']))==(s,sp,eval_seed(e))
    n,k,h=TASKS[e][1:4]
    assert d['reward'].shape==d['length'].shape==d['success'].shape==(n,k)
    assert np.isin(d['success'],[0,1]).all()
    assert ((d['length']>=1)&(d['length']<=h)).all()
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind in 'fc')
    if e in (80,81):
        assert d['cost'].shape==(n,k) and d['budget'].shape==(n,) and (d['cost']>=0).all()
    if e==82:np.testing.assert_allclose(d['reward'],d['success']*(1-.9*d['length']/h),atol=2e-6)
    if m!='DPTFull' or s!=42:
        ref=load(i,42,'DPTFull',sp)
        for col in ('world','keys','starts','order','budget'):
            assert (col in d)==(col in ref)
            if col in ref:np.testing.assert_array_equal(d[col],ref[col])
    return d


def training(i,s,m):
    f=trainfile(i,s,m)
    d=json.loads(f.read_text())
    assert d['shared']==digest(modeldir(PARENTS[i],s)/'shared2000.msgpack')
    assert d['sha']==digest(f.with_suffix('.msgpack')) and d['protocol']==digest(SPEC)
    assert (d['seed'],d['method'])==(s,m)
    assert [r['train/updates'] for r in d['rows']]==list(range(2100,4001,100))
    assert d['steps']>0 and d['expert_steps']>0
    assert all(np.isfinite(list(r.values())).all() for r in d['rows'])
    return d


def jobs(i,partial=False):
    if partial and not (ROOT/f"reports/E{PARENTS[i]}.md").exists():return
    e=ENV[i]
    title,n,k,h,*_=TASKS[e]
    exp=f'E{i}'
    for s in SEEDS:
        for job,names in [('eval',METHODS),('train',NEW)]:
            for m in names:
                if job=='train':
                    if partial and not trainfile(i,s,m).exists():continue
                    rows=training(i,s,m)['rows']
                else:
                    if partial and not all(path(i,s,m,sp).exists() for sp in SPLITS):continue
                    rows=[{} for _ in range(k)]
                    for sp in SPLITS:
                        c=curves(metrics(load(i,s,m,sp)))
                        for t,row in enumerate(rows):
                            row[sp+'/episode']=t+1
                            row.update({sp+'/'+key:float(v[t]) for key,v in c.items()})
                meta,_=package(exp,title+' estimated feedback','AdaptFM',m,s,rows,
                      eval_seed=eval_seed(e),K=k,H=2 if e==90 else h,trials_per_split=n,retained_history=True,
                      required_baselines=['DPT','ASTEROID'],environment=title,protocol_sha=digest(SPEC),
                      evaluation_protocol=SPEC.name,source=path(i,s,m,'ID').name.split('-')[0],
                      context_length=k*h,estimated_actor_input=m.startswith('Est'))
                meta['job_type']=job
                if job=='train':meta['id']+='train'
                meta['tags'].extend(['estimated-feedback','paired'])
                meta['config'].update(comparison_suite='Estimate-'+exp,comparison_variable='rollout_training_code',
                    training_budget='archived evaluation' if m in REUSE else 'shared 2000 + 2000 x 64, own 32',
                    updates=4000 if job=='train' else 0)
                yield meta,rows


def upload(i):
    from e40_stream import main
    main(lambda:((meta,rows) for meta,rows in jobs(i,True)
                 if not (ROOT/'reports/wandb'/(meta['id']+'.json')).exists()))


def extra(i,paths):
    lines=['# Run and reproduction check','',f'[Existing training amount](../E{PARENTS[i]}/training.md) · [Original policy](../E{ENV[i]}/training.md)',
           'Fixed estimator. Each branch ran an additional 2,000×64 from the Adam state at 2,000 updates, using 32 demonstration rows and 32 self-visit rows. Each Visit and Est share the same collection, so the collection amount is counted once. Collection time may include compilation.',
           '','|Seed|Branch|Parameters|Demonstrations|Self visits and expert labels|Collection seconds|Training seconds|Last loss|Max BC reproduction difference|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    sens=['# Conditional action difference','',
        'Two independent samples are made at the episode start of the same training visit history, and only the controller is changed at the same public observation at a middle time point. Energy is the mean squared distance of continuous actions or discrete action-probability vectors. For discrete actions the mode-action change rate is also recorded. The two outputs of Point are always equal. Interpret it as sensitivity at training states. Do not compare directly with the Teacher-baseline retention rate of E69.',
        '','|Seed|Method|Existing energy|New energy|Ratio|Existing change %|New change %|Per-episode estimated-code MSE|','|---|---|---:|---:|---:|---:|---:|---|']
    replay=['','## Auxiliary retraining for seeds with large BC weight reproduction error','',
        'Separately from the existing Adapt, the original true-input collection and 2,000 training updates were reproduced in the same run. The original verdict keeps the archived original comparison group. If there is nothing to reproduce, the table is empty.',
        '','|Seed|Split|Method|Additional collection|Cumulative Return|Mean Cost|Episode violation %|','|---|---|---|---:|---:|---:|---:|']
    aux=[]
    for s in SEEDS:
        for m in NEW:
            d=training(i,s,m)
            kind=m.removeprefix('Est').removeprefix('Visit')
            src=modeldir(i,s)/(kind+'-proposals.npz')
            assert d['proposal_sha']==digest(src)
            with np.load(src) as z:
                assert z['counts'].sum()==d['steps'] and np.isfinite(z['z']).all()
                err=((z['z']-z['truth'][:,None])**2).mean((0,2))
            old,new=d['base'],d['probe']
            ratio='—' if old['energy']==0 else f"{new['energy']/old['energy']:.4f}"
            flip=lambda v:'—' if v is None else f'{100*v:.2f}'
            sens.append(f"|{s}|{m}|{old['energy']:.6g}|{new['energy']:.6g}|{ratio}|{flip(old['flip'])}|{flip(new['flip'])}|"+', '.join(f'{v:.5g}' for v in err)+'|')
            lines.append(f"|{s}|{m}|{d['parameters']}|{d['expert_steps']}|{d['steps']}|{d['collection_seconds']:.2f}|{d['elapsed']:.2f}|{d['rows'][-1]['train/loss']:.6g}|{d['bc_error']:.6g}|")
        if d.get('demo_delta'):
            aux.append(f"- **Reproduction mismatch** s{s} demonstration row difference {d['demo_delta']:+d}, loss difference at the first 100 updates {d['first_loss_diff']:.6g}. The original verdict preserves only the arithmetic values. Refer to the same-run comparison; interpretation on hold until independent reproduction.")
        if d['bc_error']>=2.e-5 or d.get('demo_delta'):
            record=json.loads(trainfile(i,s,'ReplayFM').read_text())
            assert digest(trainfile(i,s,'ReplayFM').with_suffix('.msgpack'))==record['sha']
            for sp in SPLITS:
                paths.add(path(i,s,'ReplayFM',sp))
                for m in ('AdaptFM','ReplayFM','EstFM'):
                    c=curves(metrics(load(i,s,m,sp)))
                    vals='|'.join(f'{c[k][-1]:.5f}' if k in c else '—' for k in ('cumulative_return','mean_cost','cumulative_violation'))
                    replay.append(f"|{s}|{sp}|{m}|{record['steps'] if m=='ReplayFM' else '—'}|{vals}|")
            r=lambda m:load(i,s,m,'OOD')['reward'].sum(1).mean()
            aux.append(f"- s{s} EstFM − original AdaptFM {r('EstFM')-r('AdaptFM'):+.4f}, EstFM − retrained AdaptFM {r('EstFM')-r('ReplayFM'):+.4f}")
    (out(i)/'sensitivity.md').write_text('\n'.join(sens)+'\n')
    (out(i)/'training.md').write_text('\n'.join(lines+replay)+'\n')
    return aux


def build(i):
    from control_report import episode_tables
    guard(i)
    e=ENV[i]
    title,n,k,h,*_,threshold=TASKS[e]
    d=out(i)
    ex=f'E{i}'
    lines=[f'# {ex} · {title} self-history distillation of the estimated code','',
           f'Training 42·43·44, evaluation {eval_seed(e)}, {n} tasks each for ID and OOD, K={k}, H={2 if e==90 else h}. Completed-transition history kept across episodes.',
           'Mean Cost and episode violation rate were computed with the budget restored every episode.' if e in (80,81) else 'This task has no Cost or violation budget.',
           f'[Per-episode and per-seed results]({ex}/episodes.md) · [Paired differences and intervals]({ex}/paired.csv) · [Training and reproduction]({ex}/training.md) · [Action sensitivity]({ex}/sensitivity.md) · [Original experiment](E{PARENTS[i]}.md) · [Change log]({ex}/checks.md) · [Design review](../checks/E102-112-design.md)']
    table,episodes,scores,paths=episode_tables(i,k,lines,METHODS,path,load)
    aux=extra(i,paths)
    pairs=[(a+kind,b+kind) for kind in ('FM','Gaussian','Point') for a,b in
           (('Est','Adapt'),('Visit','Adapt'),('Est','Visit'))]
    pairs+=[(a,b) for a in NEW for b in ('DPTFull','ASTEROIDFull','FM1Full','FMStudent')]
    pairs+=[(a+'FM',a+b) for a in BRANCHES for b in ('Gaussian','Point')]
    draws=np.random.default_rng(eval_seed(e)).integers(n,size=(2000,n))
    records=[]
    for a,b in pairs:
        rows=contrast(i,scores,a,b,draws)
        records+=rows
        r=next(v for v in rows if v['split']=='OOD' and v['metric']=='return')
        if (a,b)==pairs[0]:
            verdict=decision(rows,threshold)
            lines+=['',f"**Original verdict {verdict}** · EstFM − AdaptFM · OOD Δcumulative Return {r['delta']:+.4f} [95% {r['lower']:+.4f}, {r['upper']:+.4f}], positive {r['wins']}/3, threshold {threshold}.",
                    'Per-seed ΔReturn '+', '.join(f"{s} {r[f's{s}']:+.4f}" for s in SEEDS)+'.']
            for sp in SPLITS:
                lines.append('- '+sp+' '+' · '.join(f"Δ{v['metric']} {v['delta']:+.4f}" for v in rows if v['split']==sp))
            lines+=['','|Auxiliary contrast|Split|Δcumulative Return|Δmean Cost|Δepisode violation %p|Δmean success %p|','|---|---|---:|---:|---:|---:|']
        elif (a,b) in pairs[1:9] or (a=='EstFM' and b in ('DPTFull','ASTEROIDFull','EstPoint','EstGaussian')):
            for sp in SPLITS:
                values={row['metric']:row['delta'] for row in rows if row['split']==sp}
                lines.append(f'|{a} − {b}|{sp}|'+
                    '|'.join(f'{values[name]:+.4f}' if name in values else '—' for name in ('return','cost','violation','success'))+'|')
    lines+=['','Adapt collected using the true or demonstration commands. Visit and Est receive the estimate, visit the same states and learn the actions of the ground-truth expert. Visit replaces only the training input with the truth, while Est trains on the estimate used for the visit as is. In the additional 2,000 updates, half of every batch is existing demonstrations.',
            'A separate controller per estimator. The existing 12 methods reuse the same evaluation arrays. The primary contrast is a system effect. One sample was kept per episode. Action sensitivity measured on early training histories is not evidence of multimodality or generalization.',
            'After the seed mean, the same tasks were paired and resampled 2,000 times. These are development-task results that do not reflect seed uncertainty or multiple comparisons. The per-seed values and intervals of all auxiliary contrasts are in paired.csv.']
    if e==89:lines.append('In Push, past command demonstrations and the actual goal labels can conflict. Visit − Adapt also includes the label change.')
    if e==90:lines.append('Alchemy is an OOD with the order of the same rules changed. One decision and automatic submission form one episode, so FM1Full and FMStudent are the same.')
    if aux:lines+=['','For seeds with large BC reproduction error, the OOD differences against the original control and the retrained control were compared. If the direction changes, interpretation is withheld.',*aux]
    lines+=table+['',f'In local W&B, group by comparison_suite=Estimate-{ex}, job_type=eval, config.method. Show cumulative_return, mean_cost, cumulative_violation, mean_success on ID/episode and OOD/episode. For training, look at train/updates and train/loss.']
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    csvout(d/'paired.csv',records)
    assert len(list(jobs(i)))==72
    report(ex,lines,verdict,sorted(paths),lambda:jobs(i))


if __name__=='__main__':
    build(int(sys.argv[1]))
