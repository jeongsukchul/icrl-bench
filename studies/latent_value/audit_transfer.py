"""Post-hoc E04/E10/E18 audit of existing arrays. No model fitting or new trials."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from paths import I, ROOT, REPO, ES, SEEDS, SPLITS, raw, read, sha

DEST = REPO/'research/evidence/2026-12-18/latent_audit'
ES = {**ES, 'E04':2026121801}
SEEDS = {**SEEDS, 'E04':range(42,45)}
FILES = {e:read(ROOT/'reports'/e/'verified.json')['files'] for e in ('E10','E18')}


def datasets(e,s,sp):
    if e=='E04':
        for name in ['student_goal','student_raw','reference']:
            yield name, I/'out'/f'{name}_{s}'/(sp+'.npz')
    elif e=='E10':
        for name in ['goal','raw']:
            yield name, raw(e,s,sp,name)
    else:
        yield 'frozen', raw(e,s,sp)


def breakdown(r,c,b):
    assert r.shape==c.shape==(256,20) and b.shape==(256,)
    assert np.isin(r,[0,1]).all() and (c>=0).all()
    seen = r.cumsum(-1)>0
    before = (~seen).sum(-1)
    after = (seen & (r==0)).sum(-1)
    np.testing.assert_array_equal(r.sum(-1),20-before-after)
    v = 100.*(c>b[:,None])
    return dict(R=r.sum(1),C=c.mean(1),V=v.mean(1),reach5=100*seen[:,4],reach20=100*seen[:,-1],
                missed_before=before,missed_after=after,late=r[:,5:].sum(1))


def rows(e,sp,method,d):
    for s in [*SEEDS[e],'mean']:
        part = {k:(a if s=='mean' else a[s-42]) for k,a in d.items()}
        yield dict(study=e,split=sp,arm=method,seed=s,**{k:float(a.mean()) for k,a in part.items()})


def distance_check(s,sp,name,z):
    """Compare action MSE on the *same* refresh when the two latent shifts have similar lengths."""
    a,b=map(list(z['methods']).index,['resample','exchange'])
    dx,dy=z['latent_error'][[a,b]].astype(float)
    ax,ay=z['actor_error'][[a,b]].astype(float)
    valid=z['valid'].astype(bool)
    assert not valid[:,0,0].any()
    for tol in [None,.05,.1,.2]:
        match = valid.copy()
        if tol is not None:
            match &= (np.minimum(dx,dy)>0) & (np.maximum(dx,dy)<=(1+tol)**2*np.minimum(dx,dy))
        # Use same weighting as E10: average refreshes within task, then tasks.
        n=match.sum((1,2))
        def task_mean(x):
            values=(x*match).sum((1,2))
            return float((values[n>0]/n[n>0]).mean())
        yield dict(split=sp,student=name,seed=s,tolerance='all' if tol is None else tol,
                   count=int(n.sum()),retained_pct=100*n.sum()/valid.sum(),tasks=int((n>0).sum()),
                   resample_z=task_mean(dx),exchange_z=task_mean(dy),
                   resample_act=task_mean(ax),exchange_act=task_mean(ay),delta_act=task_mean(ay-ax))


def save(name,rows):
    with (DEST/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    results,curves,matched,log,inputs=[],[],[],[],[]
    for e in ('E04','E10','E18'):
        for sp in SPLITS:
            arrays=defaultdict(list)
            world={}
            for s in SEEDS[e]:
                for name,file in datasets(e,s,sp):
                    digest=sha(file)
                    if e!='E04':
                        assert FILES[e][file.name]==digest
                    inputs.append(dict(study=e,split=sp,seed=s,source=str(file.relative_to(REPO)),sha256=digest))
                    with np.load(file,allow_pickle=False) as z:
                        assert z['eval_seed']==ES[e] and z['reward'].shape[-1]==20
                        assert z['length'].max()==75 and z['length'].min()>0
                        if e!='E10': assert z['H']==75 and z['K']==20
                        for k in ['layouts','budgets','seeds']:
                            np.testing.assert_array_equal(world.setdefault(k,z[k]),z[k])
                        if e=='E10':
                            matched.extend(distance_check(s,sp,name,z))
                        methods=list(z['names' if e=='E04' else 'methods'])
                        if e=='E04' and name!='reference':
                            tag=name.split('_')[1]
                            d=I/'bw/training'/f'{tag}_s{s}'
                            checkpoint=read(d/'complete.json')
                            assert checkpoint['checkpoint_sha256']==sha(d/checkpoint['checkpoint'])==z['hashes'][0]
                            with np.load(raw('E10',s,sp,tag)) as later:
                                assert later['sha']==z['hashes'][0]
                            if sp=='ID':
                                import json
                                cfg=read(d/'config.json')
                                metrics=[json.loads(line) for line in (d/'metrics.jsonl').read_text().splitlines()]
                                train=[r for r in metrics if r['stage']=='training']
                                assert train[-1]['updates']==checkpoint['updates']
                                assert all(r['fm_updates']==0 for r in train)
                                m=read(I/'out'/f'inference_{s}'/'trained.json')['gaussian']
                                log.append(dict(student=tag,seed=s,transitions=checkpoint['steps'],
                                    updates=checkpoint['updates'],utd=checkpoint['sampled_transitions']/checkpoint['steps'],
                                    valid_per_update=checkpoint['sampled_transitions']/checkpoint['updates'],
                                    final_lambda=train[-1]['lambda_value'],lambda_drops=int((np.diff([r['lambda_value'] for r in train])<0).sum()),
                                    same_teacher_E18=m['teacher_sha256']==cfg['teacher_sha256'],
                                    same_adapter_E18=m['sha256']==cfg['adapter_sha256']))
                        for i,method in enumerate(methods):
                            key=name+'_'+method
                            arrays[key].append([z['reward'][i],z['cost'][i],z['budgets']])
            data={}
            for key,values in arrays.items():
                rr,cc,bb=[np.stack(v).astype(float) for v in zip(*values)]
                per=[breakdown(r,c,b) for r,c,b in values]
                data[key]={k:np.stack([v[k] for v in per]) for k in per[0]}
                results.extend(rows(e,sp,key,data[key]))
                vv=100.*(cc>bb[:,:,None])
                for k in range(20):
                    step=dict(reward=rr[...,k],cost=cc[...,k],violation=vv[...,k],
                        cumulative_return=rr[...,:k+1].sum(-1),cumulative_cost=cc[...,:k+1].sum(-1),
                        mean_cost=cc[...,:k+1].mean(-1),cumulative_violation=vv[...,:k+1].mean(-1))
                    curves.extend(dict(k=k+1,**row) for row in rows(e,sp,key,step))
            if e=='E04':
                delta=np.stack([(data['student_goal_sample8'][k]-data['student_raw_sample8'][k]).mean(1)
                                for k in ('R','C','V')],1)
                np.testing.assert_allclose(delta,read(ROOT/'checks/E04-gate.json')['delta'][sp],atol=1e-8)
    for name,d in [('endpoints',results),('episodes',curves),('matched',matched),('training',log),('sources',inputs)]:
        save(name+'.csv',d)
        print(name,len(d))


if __name__=='__main__':
    main()
