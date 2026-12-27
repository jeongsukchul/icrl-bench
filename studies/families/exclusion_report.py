"""Paired evaluation & repeat diagnostics, E144."""
import json
from itertools import product
import numpy as np
from route_evidence import (METHODS, REPLAY, NEW, DIRECT, PLAN, SEEDS, SPLITS,
                            source, test, out, digest, raw, modeldir)
from prior_report import verdict
from commit_report import metrics
from results import curves
from shape_publish import package,report


def dark_repeat(a):
    xy = a['executed'][...,:2]*1.5
    near = np.linalg.norm(xy[:,:,None]-xy[:,None,:],axis=-1)<=.30
    hit = a['success'].astype(bool)
    eligible = (hit.cumsum(1)==hit)&(np.arange(20)>0)
    return (np.tril(near,-1).any(2)&eligible).sum(),eligible.sum()


def counts(flags):
    eligible,gate,badg,y,bady,outside,seen = np.moveaxis(flags,-1,0)
    assert not (seen&eligible).any()
    return np.array([(badg&gate).sum(),gate.sum(),(bady&y).sum(),y.sum(),
                     (eligible & (badg|bady)).sum(),eligible.sum(),(outside&eligible).sum()])


def pct(x,n):
    return f'{x/n*100:.2f}% ({x}/{n})' if n else '—'


def fmt(xs):
    return '|'.join(f'{v:.4f}' for v in xs)+'|'


def build():
    folder = out(144)
    assert digest(PLAN)==digest(folder/'registered.md')
    anchors,values,paths,jobs,repeats,dark = {},{},{},[],{},{}
    for s,m in product(SEEDS,METHODS):
        rows = [dict(episode=t+1) for t in range(20)]
        names = []
        for sp in SPLITS:
            path = source(141,s,m,sp) if m in DIRECT else raw(144,s,m,sp)
            paths[path.name] = path
            names.append(path.name)
            with np.load(path) as f:
                assert f['method']==m and f['split']==sp and f['seed']==s and f['eval_seed']==test(137)
                for field in ['world','starts','budget']:
                    np.testing.assert_array_equal(anchors.setdefault((sp,field),f[field]),f[field])
                r,c,l = f['reward'],f['cost'],f['length']
                assert r.shape==c.shape==l.shape==(256,20)
                assert not f['budget'].any() and np.isin(c,[0,1]).all() and np.isin(r,[0,1]).all()
                assert (r+c<=1).all() and ((l>=1)&(l<=75)).all()
                np.testing.assert_array_equal(r,f['success'])
                if m not in DIRECT:
                    assert f['protocol']==digest(PLAN) and f['actor_sha']==digest(modeldir(93,s)/'Adapt.msgpack')
                    for field in ['cost','reward']:
                        np.testing.assert_array_equal(f[field],f['step_'+field].sum(2))
                    flags = f['flags']
                    repeats[sp,m,s] = counts(flags)
                    if m in REPLAY:
                        old = source(141,s,m,sp)
                        paths[old.name] = old
                        with np.load(old) as ref:
                            for field in ['world','starts','budget','reward','cost','length','executed']:
                                np.testing.assert_array_equal(f[field],ref[field])
                        dp = source(142,s,m,sp)
                        paths[dp.name] = dp
                        with np.load(dp) as ref:
                            assert ref['eval_seed']==test(138)
                            dark[sp,m,s] = dark_repeat(ref)
                d = metrics(f)
                d['missed'] = (d['post_opportunities'] & (r==0)).astype(float)
                d['earlycost'] = c*~d['post_opportunities']
                d['latecost'] = c*d['post_opportunities']
                values[sp,m,s] = d
                cv = curves(d)
                for t,row in enumerate(rows):
                    row.update({sp+'/'+key:float(v[t]) for key,v in cv.items()})
                    row[sp+'/episode'] = t+1
        meta,_ = package('E144','HiddenRoute failure evidence','Uniform',m,s,rows,
                         environment='HiddenRoute',eval_seed=test(137),K=20,H=75,trials_per_split=256,
                         retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,
                         required_baselines=list(DIRECT),source_files=names)
        meta['job_type']='eval'
        meta['config'].update(comparison_suite='RouteExclusion-E144',comparison_variable='evidence',
                              training_budget='frozen evaluation, 0 updates',research_topic='exclusion',
                              teacher='direct' if m in DIRECT else 'E93 Adapt')
        meta['tags']+=['exclusion','HiddenRoute']
        jobs.append((meta,rows))
    assert len(paths)==192 and len(jobs)==48

    def summary(d):
        return fmt([d['return'].sum(-1).mean(),d['cost'].mean(),d['violation'].mean(),
                    d['discovered'][...,4].mean(),d['discovered'][...,-1].mean(),
                    d['missed'].sum(-1).mean(),d['earlycost'].sum(-1).mean(),d['latecost'].sum(-1).mean()])

    head = 'Cumulative Return|Mean Cost|Episode violation %|Discovered within 5 %|Discovered within 20 %|Failures after discovery|Cost sum until discovery|Cost sum after discovery|'
    lines = ['|Split|Method|'+head,'|'+'---|'*10]
    seeds = ['|Split|Method|Seed|'+head,'|'+'---|'*11]
    ep = ['|Split|Method|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Cumulative episode success %|Succeeded at least once %|','|'+'---|'*13]
    diag = ['|Split|Method|Excluded corridor re-proposed|Excluded y re-proposed|Contradiction on either axis after a previous failure|y outside prior range|Near a failed DarkPoint proposal|','|'+'---|'*7]
    rv = {}
    for sp,m in product(SPLITS,METHODS):
        d = {k:np.stack([values[sp,m,s][k] for s in SEEDS]) for k in values[sp,m,42]}
        lines.append(f'|{sp}|{m}|'+summary(d))
        for s in SEEDS:
            seeds.append(f'|{sp}|{m}|{s}|'+summary(values[sp,m,s]))
        cv = curves({key:v.mean(0) for key,v in d.items()})
        for t in range(20):
            cols = ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost',
                    'cumulative_violation','success','mean_success','discovered')
            ep.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] for a in cols))
        rv[sp,m] = np.stack([d['return'].sum(2),d['cost'].mean(2),d['violation'].mean(2)])
        if m in DIRECT: continue
        a,b,c,f,x,n,v = np.sum([repeats[sp,m,s] for s in SEEDS],0)
        dp = pct(*np.sum([dark[sp,m,s] for s in SEEDS],0)) if m in REPLAY else '—'
        diag.append(f'|{sp}|{m}|{pct(a,b)}|{pct(c,f)}|{pct(x,n)}|{pct(v,n)}|{dp}|')
    lines += ['', '|Split|Comparison|Δ cumulative Return|Map 95%|42 / 43 / 44|Δ mean Cost|Δ violation %p|','|'+'---|'*7]
    tests = {}
    mix = np.random.default_rng(test(137)).multinomial(256,np.ones(256)/256,size=4000)/256
    for sp in SPLITS:
        for m,ref in [('PosteriorWrite',r) for r in METHODS if r!='PosteriorWrite']+[
                ('GateOnly','Uniform'),('YOnly','Uniform'),('PosteriorAll','PosteriorWrite')]:
            r,c,v = rv[sp,m]-rv[sp,ref]
            ds = r.mean(1)
            lo,hi = np.quantile(mix@r.mean(0),[.025,.975])
            runs = ' / '.join(f'{u:+.4f}' for u in ds)
            lines.append(f'|{sp}|{m} − {ref}|{r.mean():+.4f}|{lo:+.4f} ~ {hi:+.4f}|{runs}|{c.mean():+.4f}|{v.mean():+.4f}|')
            tests[sp,m,ref] = (r.mean(),lo,hi,ds,c.mean(),v.mean())
    decisions = []
    for ref in ['Uniform','GateOnly']:
        d = [tests[sp,'PosteriorWrite',ref] for sp in SPLITS]
        safe = all(t[4]<=.01 and t[5]<=1. for t in d)
        result = verdict(d[1],safe).replace('P1 review candidate','passed')
        decisions.append(result)
        if result!='passed':break
    decision = 'vs random '+decisions[0] + (' · vs corridor exclusion '+decisions[1] if len(decisions)>1 else '')
    front = ['# E144 · HiddenRoute failure evidence and posterior samples','',decision+'.',
             'Primary comparison PosteriorWrite − Uniform, and PosteriorWrite − GateOnly if passed. OOD cumulative Return +0.5 or more, positive lower bound of the map interval, all three seeds positive, and for ID and OOD each a mean Cost increase ≤0.01 and violation rate increase ≤1%p.',
             'Training seeds 42·43·44, evaluation 2026123130, 256 common maps each for ID and OOD, K20 H75, history kept across episodes, budget restored to 0 every episode. Map-level paired bootstrap with 4000 draws. Development maps reused, training-seed uncertainty not included.',
             'E93 Adapt frozen. Uniform is uniform every episode, GateOnly removes corridors excluded by cost, YOnly removes y values contradicted by unrewarded reach points, and PosteriorWrite applies both. All preserve the first safe corridor and the y of the first success position.',
             'PosteriorAll redraws from the posterior of y even after success. Truth is a true-input diagnostic. The direct-action controls DPTFull and ASTEROIDFull do not have this controller or hand-written memory. Write estimates from the full history and Prior from the empty prefix, then stores the confirmed values.',
             'There is no new training. The enumeration and interval computation use the known environment rules. Posterior samples do not guarantee the Bayes-optimal policy. Mean cost and violation rate are proportional in this environment.',
             '[All episodes](E144/episodes.md) · [Per seed](E144/seeds.md). In W&B compare cumulative_return, mean_cost, cumulative_violation, discovered against ID or OOD/episode.','']
    lines+=['','## Repetition diagnostics before the first success','',
            'For each axis the denominator is the episodes in which that axis is partly excluded and not yet fixed by passing or success. For contradiction on either axis and leaving the prior range, the denominator is all pre-discovery episodes with a previous failure. Leaving the y range itself is not counted as re-proposal. The denominators of the table differ per policy.',
            'DarkPoint was measured only for proposal distance ≤0.30 on the E142 data. Evaluation 2026123131, 256 each for ID and OOD, the same three seeds, K20 H75 history kept. Being close to an earlier failed proposal alone does not tell actual visitation or exclusion.','',*diag]
    for file,table in [('episodes',ep),('seeds',seeds)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report('E144',front+lines,decision,list(paths.values()),lambda:jobs)


if __name__=='__main__':
    build()
