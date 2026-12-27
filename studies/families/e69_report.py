"""Verify E69 trajectories, pair by shared map and track controller sensitivity."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import numpy as np
from common import SPLITS
from e69_specs import *
from results import curves, csvout, rid
from shape_publish import package, report

GROUPS = list(product(SEEDS,KINDS,ARMS))


def label(a,arm):
    return KINDS[a]+arm


@lru_cache(None)
def trained(s,a,arm):
    d = folder(s,a)
    info = json.loads((d/f'{arm}.json').read_text())
    assert info['seed']==s and info['arm']==arm and info['estimator']==a
    assert info['sha']==digest(d/f'{arm}.msgpack')
    assert info['teacher']==digest(teacher(s)/'policy.msgpack')
    assert info['student']==digest(model(s,a)/'model.msgpack')
    assert info['protocol']==digest(PROTOCOL)==digest(OUT/'registered.md')
    for field,f in [('source','e69_train'),('simulator','e50_eval'),('specs','e69_specs')]:
        assert info[field]==digest(REPO/f'studies/families/{f}.py')
    assert info['lam']==(5 if arm in ('Relation','Both') else 0)
    assert info['online']==(arm in ('OnPolicy','Both'))
    assert info['steps']==(0 if arm=='Frozen' else 4000)
    assert [r['train/updates'] for r in info['rows']]==list(range(0,info['steps']+1,100))
    assert info['rows'][0]['val/relation_error']<1e-9
    if info['steps']:
        ids = []
        for i in range(4):
            ck = d/f'{arm}-round{i+1}.msgpack'
            part = json.loads(ck.with_suffix('.json').read_text())
            assert part['sha']==digest(ck)
            assert 162*K<=part['transitions']==info['counts'][i]<=162*K*H
            ids.extend(part['ids'])
        assert info['sha']==part['sha']
        split = ROOT.parent/'transfer_interventions_1217/estimator/inputs/split.json'
        assert ids==json.loads(split.read_text())['train']
    return info


@lru_cache(None)
def checked(s,a,arm,sp):
    info = trained(s,a,arm)
    with np.load(raw(s,a,arm,sp)) as d:
        assert d['seed']==s and d['split']==sp and d['eval_seed']==ES and d['arm']==arm
        assert tuple(d['methods'])==MODES and info['sha']==d['actor']
        for k in ('protocol','teacher','student','source','archive','simulator','specs'):
            assert info[k]==d[k]
        layout,b = d['layout'],d['budget']
        assert layout.shape==(N,9,2) and len(np.unique(layout,axis=0))==N
        assert np.isfinite(layout).all() and b.shape==(N,) and np.all((b>=10)&(b<=50))
        for k,v in zip(('offsets','gains'),shifts(sp)):
            np.testing.assert_array_equal(d[k],v)
        identity = sha256(b''.join(d[k].tobytes() for k in
                          ('layout','budget','keys','innovations','offsets','gains'))).hexdigest()
        r,c,l = (d[k] for k in ('reward','cost','length'))
        assert r.shape==c.shape==l.shape==(2,N,K) and np.isin(r,[0,1]).all()
        assert np.all((l>=1)&(l<=H)) and np.all(l[r==0]==H) and np.all((c>=0)&(c<=5*l))
        before = r[0].cumsum(1)==r[0]
        for k in ('reward','cost','length','code','action','sigma'):
            x = d[k]
            assert np.isfinite(x).all()
            np.testing.assert_array_equal(x[0][before],x[1][before])
        assert abs(d['code']).max()<=1 and abs(d['action']).max()<=1
        data = {}
        for i,mode in enumerate(MODES):
            v = c[i]>b[:,None]
            data[mode] = dict(cost=c[i],length=l[i],violation=100.*v,
                              discovered=100.*(r[i].cumsum(1)>0),pre_violations=v*before,
                              post_failures=(1-r[i])*(~before),post_opportunities=1.*(~before))
            data[mode]['return'] = r[i]
        return identity,data


def job(s,a,arm,mode=None):
    info = trained(s,a,arm)
    name = label(a,arm)
    kind = 'train' if mode is None else 'eval'
    suffix = mode or ''
    if mode:
        rows = [{} for _ in range(K)]
        for sp in SPLITS:
            data = curves(checked(s,a,arm,sp)[1][mode])
            for i,row in enumerate(rows):
                row[sp+'/episode'] = i+1
                row.update({sp+'/'+k:float(v[i]) for k,v in data.items()})
    else:
        rows = info['rows']
    meta,_ = package('E69','P1 distillation',label(a,'Offline')+suffix,name+suffix,s,rows,
                     eval_seed=ES,K=K,H=H,trials_per_split=N,retained_history=True,
                     estimator=a,arm=arm,relation_lambda=info['lam'],on_policy=info['online'],
                     new_steps=sum(info['counts']) if info['online'] else 0,protocol=PROTOCOL.stem)
    meta.update(id=rid('E69',kind+name+suffix,s),job_type=kind)
    meta['config'].update(comparison_suite='DP-P1-69',comparison_variable='history_source_x_relation',
                          updates=info['steps'],training_budget='4x1000 B64' if info['steps'] else 'Frozen')
    meta['tags'].append('compare-fm-gaussian')
    return meta,rows


def jobs69():
    for s,a,arm in GROUPS:
        for mode in MODES:
            yield job(s,a,arm,mode)
        if arm!='Frozen':
            yield job(s,a,arm)


def contrast(x,y):
    r = x['return'].sum(-1)-y['return'].sum(-1)
    means = r.mean(1)
    ids = np.random.default_rng(ES).integers(N,size=(5000,N))
    lo,hi = np.quantile(r.mean(0)[ids].mean(1),[.00625,.99375])
    dc = (x['cost']-y['cost']).mean()
    dv = (x['violation']-y['violation']).mean()
    rate = lambda d:d['cost'].sum()/d['length'].sum()
    du = rate(x)-rate(y)
    return dict(R=r.mean(),C=dc,V=dv,per_step=du,lo=lo,hi=hi,wins=int((means>0).sum()),
                safe=dc<=.5 and dv<=1 and du<=.01,**{f's{s}':v for s,v in zip(SEEDS,means)})


def verdict(v):
    x,y = v['OOD'],v['ID']
    if x['hi']<.5:
        return 'practical improvement rejected'
    if not x['safe'] or not y['safe']:
        return 'on hold (safety limit exceeded)'
    if x['R']>=.5 and x['lo']>0 and x['wins']>=2 and y['R']>=-.25:
        return 'follow-up candidate'
    return 'on hold'


def prepare():
    archive=REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz'
    with np.load(archive) as f:
        known={row.tobytes() for row in f['layout'].astype(np.float32)}
    for sp in SPLITS:
        with np.load(raw(SEEDS[0],'fm','Frozen',sp)) as f:
            maps={row.tobytes() for row in f['layout'].astype(np.float32)}
            assert len(maps)==N and known.isdisjoint(maps)
            known.update(maps)
    identities,paths,stats = {},[],{}
    runs,history,episodes,seedrows,details,pairs = [],[],[],[],[],[]
    for s,a,arm in GROUPS:
        info = trained(s,a,arm)
        runs.append(dict(method=label(a,arm),seed=s,new_steps=sum(info['counts']) if info['online'] else 0,
                         training_rows=sum(info['counts']),**{k:v for k,v in info['rows'][-1].items() if k.startswith('val/')}))
        for sp in SPLITS:
            ident,_ = checked(s,a,arm,sp)
            assert identities.setdefault(sp,ident)==ident
            paths.append(raw(s,a,arm,sp))
    assert len(set(identities.values()))==2 and len(set(paths))==60
    history += ['# E69 · Per-episode adaptation','',f'Evaluation {ES}, {N} tasks each for ID and OOD, models 42–44, K20 H75, history kept. Violation is the fraction (%) over the per-episode budget.']
    panels = []
    for mode in MODES:
        panels += ['',f'## {mode}','','|Method|Split|Cumulative Return / mean Cost / violation rate|Discovered within 5·20|Violations until discovery|Failures thereafter / remaining episodes|',
                   '|---|---|---:|---:|---:|---:|']
        for a,arm,sp in product(KINDS,ARMS,SPLITS):
            method = label(a,arm)
            items = [checked(s,a,arm,sp)[1][mode] for s in SEEDS]
            data = {k:np.stack([item[k] for item in items]) for k in items[0]}
            stats[mode,a,arm,sp] = data
            cs = [curves(v) for v in items]
            avg = {k:np.mean([v[k] for v in cs],axis=0) for k in cs[0]}
            history += ['',f'## {method} {mode} {sp}','','|k|Return|Cost|Violation %|Cumulative R|Cumulative C|Mean C|Cumulative episode violation %|Discovered %|',
                        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            fields = ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered')
            for i in range(K):
                row = dict(method=method,mode=mode,split=sp,k=i+1)
                episodes.append(dict(**row,**{k:v[i] for k,v in avg.items()}))
                for s,c in zip(SEEDS,cs):
                    seedrows.append(dict(**row,seed=s,**{k:v[i] for k,v in c.items()}))
                history.append(f'|{i+1}|'+''.join(f'{avg[k][i]:.4f}|' for k in fields))
            r,c,v = (avg[k][-1] for k in ('cumulative_return','mean_cost','cumulative_violation'))
            f,g = avg['discovered'][[4,19]]
            t,u,b = (avg[k].sum() for k in ('pre_violations','post_failures','post_opportunities'))
            panels.append(f'|{method}|{sp}|{r:.3f} / {c:.3f} / {v:.2f}%|{f:.2f}% / {g:.2f}%|{t:.3f}|{u:.3f} / {b:.3f}|')
    tests = []
    for mode,a in product(MODES,KINDS):
        for x,y in [('Relation','Offline'),('OnPolicy','Offline'),('Both','Offline'),
                    ('Both','OnPolicy'),('Both','Relation'),*((x,'Frozen') for x in ARMS[1:])]:
            vals = {}
            for sp in SPLITS:
                diff = contrast(stats[mode,a,x,sp],stats[mode,a,y,sp])
                vals[sp] = diff
                pairs.append(dict(mode=mode,estimator=a,arm=x,ref=y,split=sp,**diff))
            if mode=='Base' and y=='Offline' and x in ('Relation','OnPolicy'):
                tests.append((label(a,x),verdict(vals),vals))
        for sp in SPLITS:
            def endpoints(x):
                m = stats[mode,a,x,sp]
                return np.array([m['return'].sum(-1).mean(),m['cost'].mean(),m['violation'].mean()])
            delta = endpoints('Both')-endpoints('Relation')-endpoints('OnPolicy')+endpoints('Offline')
            details.append(dict(mode=mode,estimator=a,split=sp,R=delta[0],C=delta[1],V=delta[2]))
    title = ' · '.join(n+' '+v for n,v,_ in tests)
    lines = ['# E69 · DarkPoint P1 distillation','',f'**{title}**','',
             f'Evaluation {ES}, {N} common maps each for ID and OOD, K20 H75, history kept, budget restored every episode. The three seeds 42·43·44 are fixed and paired at the map level. Mix perturbation applied from episode 2.',
             'Frozen feeds the estimated z into the Teacher actor. Offline is KL on stored histories, Relation adds preservation of action differences, OnPolicy is KL on the states and histories visited by the Student, and Both applies both changes. Estimator frozen, 1000 updates on each bundle of 162 maps for 4000 updates in total. OnPolicy and Both incur additional rollout cost.',
             'Base redraws a sample every episode. Hold uses the noise of the first success together with the updated history. The violation count until discovery includes the discovery episode. Failures thereafter and opportunities are means per map over all maps.',
             '[All episodes](E69/episodes.md) · [Per seed](E69/seeds.csv) · [Contrasts](E69/paired.csv) · [Interaction](E69/interaction.csv) · [Validation and transition counts](E69/training.csv) · [Design review](../checks/E69-design.md) · [Code review](../checks/E69-code.md) · [Independent check](../checks/E69-audit.log)','',
             'The primary contrast is against Offline of the same estimator under Base. Required: OOD cumulative Return +0.5, positive lower bound of the 98.75% map interval, improvement in 2/3 seeds, and ID −0.25 or more. On both splits, up to mean Cost +0.5, violation rate +1%p and cost per control +0.01 are allowed. Intervals do not include seed variation.',
             'This cannot be read as a verdict of being better than frozen or as an effect specific to FM. A single fixed value λ=5, simultaneous change of visited history and state, and last-bundle bias remain.','','|Method|Split|ΔR / ΔC / violation rate diff %p|ΔR interval|Improved seeds|Δcost/control|Safety limit|','|---|---|---:|---:|---:|---:|---|']
    for n,_,values in tests:
        for sp,x in values.items():
            lines.append(f"|{n}|{sp}|{x['R']:+.3f} / {x['C']:+.3f} / {x['V']:+.2f}|[{x['lo']:+.3f}, {x['hi']:+.3f}]|{x['wins']}/3|{x['per_step']:+.4f}|{'met' if x['safe'] else 'exceeded'}|")
    for name,rows in [('episodes',episodes),('seeds',seedrows),('training',runs),('paired',pairs),('interaction',details)]:
        csvout(OUT/(name+'.csv'),rows)
    (OUT/'episodes.md').write_text('\n'.join(history)+'\n')
    lines += panels+['','In W&B select DP-P1-69, p1-distillation. For eval compare cumulative_return, mean_cost, cumulative_violation, discovered per ID/episode and OOD/episode, and for train compare val/kl, val/relation_error, val/student_delta_sq per train/updates.']
    report('E69',lines,title,paths,jobs69)


if __name__=='__main__':
    prepare()
