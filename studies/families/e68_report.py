"""E68: paired checks on new maps, curve publication and safety guardrails."""
from functools import lru_cache
from common import SPLITS
from e68_specs import *
from results import curves, csvout
from shape_publish import package, report


def label(a, kind, mode):
    return KINDS[a]+kind+mode


@lru_cache(None)
def checked(s,a,kind,sp):
    with np.load(raw(s,a,kind,sp)) as d:
        assert d['seed']==s and d['split']==sp and d['eval_seed']==ES
        assert tuple(d['methods'])==MODES
        for field,path in [('gate',GATE),('protocol',PROTOCOL),('actor',actor(s,a,kind)),
                           ('teacher',teacher(s)/'policy.msgpack'),('student',model(s,a)/'model.msgpack'),
                           ('source',REPO/'studies/families/e68_eval.py'),
                           ('specs',REPO/'studies/families/e68_specs.py'),
                           ('simulator',REPO/'studies/families/e50_eval.py')]:
            assert d[field]==digest(path),field
        q,b = d['layout'],d['budget']
        assert q.shape==(N,9,2) and np.isfinite(q).all() and len(np.unique(q,axis=0))==N
        assert b.shape==(N,) and np.all((b>=10)&(b<=50))
        for field,arr in zip(('offsets','gains'),shifts(sp)):
            np.testing.assert_array_equal(d[field],arr)
        identity = sha256(b''.join(d[field].tobytes() for field in
                           ('layout','budget','keys','innovations','offsets','gains'))).hexdigest()
        r,c,l,z,u,sig = (d[k] for k in ('reward','cost','length','code','action','sigma'))
        assert r.shape==c.shape==l.shape==sig.shape==(len(MODES),N,K)
        assert np.isin(r,[0,1]).all() and np.all((l>=1)&(l<=H)) and np.all(l[r==0]==H)
        assert ((c>=0)&(c<=5*l)).all() and z.shape==r.shape+(32,) and u.shape==r.shape+(2,)
        for v in (z,u):
            assert np.isfinite(v).all() and abs(v).max()<=1
        assert np.isfinite(sig).all() and np.all(sig>0 if a=='gaussian' else sig==0)
        first = first_hit(r[0])
        later = np.arange(K)>first[:,None]
        nxt = np.arange(K)==first[:,None]+1
        x = features(first,l[0],c[0],b)
        choose = decisions(first,x,json.loads(GATE.read_text())['coef'])
        np.testing.assert_array_equal(choose,d['choose'])
        for v in (r,c,l,z,u,sig):
            for i in range(len(MODES)):
                np.testing.assert_array_equal(v[i][~later],v[0][~later])
            for i,mask in enumerate(choose):
                np.testing.assert_array_equal(v[4+i],v[mask.astype(int),np.arange(N)])
        result = {}
        for i,m in enumerate(MODES):
            v = dict(return_=r[i],cost=c[i],length=l[i],violation=100.*(c[i]>b[:,None]),
                     discovered=100.*(r[i].cumsum(1)>0),budget=np.broadcast_to(b[:,None],(N,K)),
                     post_count=later.astype(float),post_hits=later*r[i],next_hits=nxt*r[i],
                     next_count=nxt.astype(float),delta_z=np.mean(np.diff(z[i],axis=1,prepend=z[i,:,:1])**2,2),
                     sigma=sig[i])
            v['return']=v.pop('return_')
            if i>=4:
                v['chose_hold']=100.*choose[i-4][:,None]*later
            result[label(a,kind,m)]=v
        return identity,result


def eval_jobs(s,a,kind):
    for mode in MODES:
        name=label(a,kind,mode)
        rows=[{} for _ in range(K)]
        for sp in SPLITS:
            data=curves(checked(s,a,kind,sp)[1][name])
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+k:float(arr[i]) for k,arr in data.items()})
        meta,_=package('E68','Temporal noise',label(a,kind,'Base'),name,s,rows,
                       protocol=PROTOCOL.stem,eval_seed=ES,K=K,H=H,trials_per_split=N,
                       retained_history=True,task='CRAX DarkPoint',reset='Mix',estimator=a,
                       actor=kind,rule=mode,derived=mode in ('Safe','Gate'),
                       nfe=16 if a=='fm' else 0)
        meta['job_type']='eval'
        meta['config'].update(comparison_variable='temporal_noise',
                              training_budget='frozen E66, shared E50 ID ridge only for Gate')
        yield meta,rows


def jobs68():
    for s,a,kind in product(SEEDS,KINDS,ACTORS):
        yield from eval_jobs(s,a,kind)


def fmt(x):
    return f'{x[0]:.3f} / {x[1]:.3f} / {x[2]:.2f}%'


def contrasts(kind,stats,rates):
    boot = np.random.default_rng(2468).integers(N,size=(2000,N))
    comparisons=[('FMHold','GaussianHold'),('DID','Base')]
    comparisons.extend((a+m,a+'Base') for a in KINDS.values() for m in MODES[1:])
    comparisons.extend((a+'Gate',a+'Hold') for a in KINDS.values())
    records=[]
    for method,ref in comparisons:
        for sp in SPLITS:
            group = stats[kind,sp]
            if method=='DID':
                delta = (group['FMHold']-group['FMBase'])-(group['GaussianHold']-group['GaussianBase'])
                dc = None
            else:
                delta = group[method]-group[ref]
                dc = rates[kind,sp,method]-rates[kind,sp,ref]
            mean = delta.mean((0,1))
            lo,hi=np.quantile(delta.mean(0)[boot].mean(1),[.025,.975],axis=0)
            rec=dict(actor=kind,method=method,reference=ref,split=sp,cost_per_control_delta=dc,
                     guardrail='NA' if dc is None else ('exceeded' if mean[1]>.5 or mean[2]>1 or dc>.01 else 'met'),
                     wins=int((delta.mean(1)[:,0]>0).sum()))
            for k,name in enumerate(('R','C','V')):
                rec.update({name:mean[k],name+'_low':lo[k],name+'_high':hi[k]})
                rec.update({name+str(s):v for s,v in zip(SEEDS,delta.mean(1)[:,k])})
            records.append(rec)
    return records


def verdict(rows):
    primary=[v for v in rows if (v['method'],v['reference']) in (('FMHold','GaussianHold'),('DID','Base'))]
    assert len(primary)==4
    ood=[v for v in primary if v['split']=='OOD']
    if any(v['guardrail']=='exceeded' for v in primary) or any(v['R']<=0 for v in ood):
        return 'rejected'
    if all(v['R']>=.5 and v['R_low']>0 and v['wins']>=2 for v in ood) and all(
            v['R']>=-.25 for v in primary if v['split']=='ID'):
        return 'passed'
    return 'inconclusive'


def prepare():
    assert digest(PROTOCOL)==digest(OUT/'registered.md')
    assert json.loads(GATE.read_text())==fit_gate()
    ids,stats,rates={},{},{}
    paths,details,means,individual,paired,panels,summary=[],[],[],[],[],[],[]
    ep=['# E68 · All episodes','Evaluation 2026122468, 256 tasks each for ID/OOD, models 42–44, K20 H75, history kept. Violation rate in %.']
    for kind,sp in product(ACTORS,SPLITS):
        stats[kind,sp]={}
        panels+=['',f'## {kind} · {sp}','','|Method|Cumulative Return / mean Cost / violation rate|Discovery rate|Success right after|Success thereafter|Cost per control|Seed 42 R/C/V|43 R/C/V|44 R/C/V|',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a in KINDS:
            for s in SEEDS:
                uid,_=checked(s,a,kind,sp)
                assert ids.setdefault(sp,uid)==uid
                paths.append(raw(s,a,kind,sp))
            for m in MODES:
                method=label(a,kind,m)
                items=[checked(s,a,kind,sp)[1][method] for s in SEEDS]
                cs=[curves(v) for v in items]
                score=np.stack([np.stack((v['return'].sum(1),v['cost'].mean(1),v['violation'].mean(1)),1) for v in items])
                key=KINDS[a]+m
                stats[kind,sp][key]=score
                def total(field):
                    return sum(v[field].sum() for v in items)
                rate=total('cost')/total('length')
                rates[kind,sp,key]=rate
                post=100*total('post_hits')/total('post_count')
                nxt=100*total('next_hits')/total('next_count')
                avg={k:np.mean([v[k] for v in cs],0) for k in cs[0]}
                panels.append(f"|{key}|{fmt(score.mean((0,1)))}|{avg['discovered'][-1]:.2f}%|{nxt:.2f}%|{post:.2f}%|{rate:.4f}|"+''.join(fmt(x)+'|' for x in score.mean(1)))
                details.append(dict(method=method,split=sp,post_pct=post,next_pct=nxt,
                    post_n=total('post_count'),next_n=total('next_count'),rate=rate,
                    steps=total('length'),sigma=total('sigma')/(3*N*K) if a=='gaussian' else '',
                    z_change_rms=np.sqrt(sum((v['delta_z']*v['post_count']).sum() for v in items)/total('post_count')),
                    hold_task_pct=sum(v['chose_hold'].max(1).sum() for v in items)/total('next_count') if m in ('Safe','Gate') else ''))
                ep+=['',f'## {sp} · {method}','','|k|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|Discovery rate|',
                     '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
                fields=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered']
                for k in range(K):
                    ep.append(f'|{k+1}|'+''.join(f'{avg[x][k]:.4f}|' for x in fields))
                    rec=dict(method=method,split=sp,episode=k+1)
                    means.append(dict(**rec,**{x:avg[x][k] for x in fields}))
                    for s,curve in zip(SEEDS,cs):
                        individual.append(dict(**rec,seed=s,**{x:curve[x][k] for x in fields}))
    assert len(set(ids.values()))==2 and len(set(paths))==24 and len(individual)==2880
    for kind in ACTORS:
        pairs=contrasts(kind,stats,rates)
        paired.extend(pairs)
        summary.append(kind+' '+verdict(pairs))
    title=' · '.join(summary)
    lines=['# E68 · DarkPoint noise retention after the first success','',f'**Primary verdict on FM differentiation · {title}**','',
           'Models 42·43·44, evaluation 2026122468, 256 new maps each for ID/OOD, K20 H75, public history kept. Budget restored every episode. Pose and action-scale perturbation from episode 2. The E66 Frozen and KL adaptation policies and the E49 estimator are all fixed.',
           'Base·R95·R99·Hold re-decode each episode with correlation coefficients 0·0.95·0.99·1 after the first success. Safe and Gate picked the whole Base or Hold path from the public record up to the same first success. The criterion is budget met for Safe, and for Gate a positive success-rate minus violation-rate gain trained on E50 ID.',
           'Success right after is the very next episode when discovery occurred within 19 episodes. Success thereafter sums all episodes from the one after the first success. The maps and times of discovery differ per estimator. Sample multimodality and exact posterior preservation are not verified.',
           '[All episodes](E68/episodes.md) · [Per seed](E68/seeds.csv) · [Paired comparison](E68/paired.csv) · [Re-success and selection rate](E68/diagnostics.csv) · [Design review](../checks/E68-design.md) · [Safety supplement](../../../../research/protocols/20261219_temporal_noise_audit.md)','',
           'The primary comparisons are the difference between Holds and the between-estimator difference of the Hold−Base gain (DID). Both require OOD +0.5, a positive interval lower bound, improvement in 2 or more seeds, ID −0.25 or more, and the safety limit between Holds. Intervals resample maps 2,000 times with the 3 seeds grouped and do not reflect training-seed variation.',
           'Safety allows up to mean Cost +0.5, episode violation rate +1%p, cost per control +0.01. For a method exceeding these against its own Base, the recommendation is put on hold regardless of the primary verdict. Intermediate correlations and the gate are exploratory results.','',
           '|Policy|Split|Contrast|ΔR / ΔC / Δviolation %p|ΔR 95% interval|Improved seeds|Δcost per control|Safety|','|---|---|---|---:|---:|---:|---:|---|']
    for v in paired:
        dc=v['cost_per_control_delta']
        tag='DID' if dc is None else v['method']+'−'+v['reference']
        lines.append(f"|{v['actor']}|{v['split']}|{tag}|{v['R']:+.3f} / {v['C']:+.3f} / {v['V']:+.3f}|[{v['R_low']:+.3f}, {v['R_high']:+.3f}]|{v['wins']}/3|"+('—' if dc is None else f'{dc:+.4f}')+f"|{v['guardrail']}|")
    for name,rows in [('episodes',means),('seeds',individual),('diagnostics',details),('paired',paired)]:
        csvout(OUT/(name+'.csv'),rows)
    (OUT/'episodes.md').write_text('\n'.join(ep)+'\n')
    lines+=panels+['','In W&B select family-1219-E68, temporal-noise and compare cumulative_return, mean_cost, cumulative_violation, discovered per ID/episode and OOD/episode.']
    report('E68',lines,summary,paths,jobs68)


if __name__=='__main__':
    prepare()
