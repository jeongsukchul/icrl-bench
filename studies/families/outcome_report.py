"""Validate closed-loop attempt traces before reporting or publishing."""
import json,sys
from itertools import product
import numpy as np
from outcome_spec import *
from results import curves,LINK
from commit_report import metrics
from shape_publish import package,report

def entry(i,s,m,rows,job='eval'):
    steps=1000 if job=='train' else 0
    meta,_=package(f'E{i}',TASK[i]+' estimation and outcome memory','FirstFM',m,s,rows,environment=TASK[i],
                   eval_seed=TEST[i],K=20,H=75,trials_per_split=256,retained_history=True,
                   protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,required_baselines=['DPT','ASTEROID'])
    if steps:meta['id']+='fit'
    meta['job_type']=job
    meta['config'].update(comparison_suite=f'CodeOutcome-E{i}',comparison_variable='memory_fields',
                          updates=steps,training_budget='1000 x 32' if steps else 'frozen evaluation')
    meta['tags']+=['full-history','code-outcome',TASK[i]]
    return meta,rows

def training(i):
    jobs=[]
    for s in SEEDS:
        for arm,h in product(fitted(i),HEADS):
            m=arm+h
            path=modeldir(i,s)/(m+'.msgpack')
            if not path.with_suffix('.json').exists():continue
            info=json.loads(path.with_suffix('.json').read_text())
            assert digest(path)==info['sha'] and info['protocol']==digest(PLAN)
            assert info['rows'][-1]['train/updates']==1000
            jobs.append(entry(i,s,m,info['rows'],'train'))
    return jobs

def measure(i,s,m,anchors):
    rows=[{'episode':k+1} for k in range(20)]
    data={}
    for sp in SPLITS:
        path=raw(i,s,m,sp)
        with np.load(path) as f:
            assert f['seed']==s and f['split']==sp and f['eval_seed']==TEST[i] and f['task']==ENV[i]
            assert f['method']==m and f['protocol']==digest(PLAN)
            for k in ('world','budget','starts' if i==130 else 'keys'):
                np.testing.assert_array_equal(anchors.setdefault((sp,k),f[k]),f[k])
            r,c,l=f['reward'],f['cost'],f['length']
            assert r.shape==l.shape==c.shape==(256,20) and f['budget'].shape==(256,)
            assert np.isfinite(r+c).all() and np.array_equal(r,f['success'])
            assert (c>=0).all() and ((l>=1)&(l<=75)).all()
            if m not in DIRECT:
                z,y=f['proposed'],f['executed']
                assert z.shape==y.shape==(256,20,4 if i==130 else 18)
                assert np.isfinite(z+y).all()
                np.testing.assert_allclose(f['step_cost'].sum(2),c,rtol=1e-5)
                np.testing.assert_array_equal(f['step_reward'].sum(2),r)
                h=next(a for a in (*HEADS,'Point') if m.endswith(a))
                arm=m[:-len(h)]
                goal=slice(3,4) if i==130 else slice(0,2)
                later=r.cumsum(1)>r
                ep=r.argmax(1)
                at=np.arange(256)
                xy=f['xy'][at,ep,l[at,ep]-1]
                if i==130:xy=xy[:,1:]
                keep=later if arm!='Base' else np.zeros_like(later)
                np.testing.assert_allclose(y[...,goal],np.where(keep[...,None],xy[:,None],z[...,goal]))
                if i==131:np.testing.assert_array_equal(y[...,2:],z[...,2:])
                elif arm!='H':
                    np.testing.assert_array_equal(y[...,:3].argmax(-1),z[...,:3].argmax(-1))
                if arm!='Base':
                    ref={'G':'E','J':'F'}.get(arm,'Base')
                    with np.load(raw(i,s,ref+h,sp)) as b:
                        through=2 if arm in ('G','J') else 1
                        for field in ('reward','cost','length','proposed','executed'):
                            np.testing.assert_array_equal(f[field][:,:through],b[field][:,:through])
                        if arm=='First':
                            mask=b['reward'].cumsum(1)==b['reward']
                            for field in ('reward','cost','length'):
                                np.testing.assert_array_equal(f[field][mask],b[field][mask])
            d=metrics(f)
        data[sp]=d
        cv=curves(d)
        for k,row in enumerate(rows):
            row.update({sp+'/'+a:float(v[k]) for a,v in cv.items()})
            row[sp+'/episode']=k+1
    return entry(i,s,m,rows),data

def summary(d):
    r=d['return']
    post=d['post_opportunities']
    return [r.sum(-1).mean(),d['cost'].mean(),d['violation'].mean(),d['discovered'][...,-1].mean(),
            ((1-r)*~post).sum(-1).mean(),((1-r)*post).sum(-1).mean(),
            100*d['post_successes'].sum()/post.sum() if post.any() else np.nan]

def fmt(xs):
    return '|'.join('—' if not np.isfinite(x) else f'{x:.4f}' for x in xs)

def verdict(delta,low,high,seeds,safe,specific):
    if high<.5 or not safe:
        return 'expansion stopped'+(' (safety limit exceeded)' if not safe else ' (practical threshold not met)')
    if delta>=.5 and low>0 and min(seeds)>0:
        return 'performance supported, '+('candidate for a code-outcome pairing effect' if specific else 'pairing effect unverified')
    return 'on hold'

def build(i):
    check(i)
    paths=[]; jobs=[]; anchors={}; values={}
    for s,m in product(SEEDS,METHODS):
        entry_,data=measure(i,s,m,anchors)
        jobs.append(entry_)
        for sp in SPLITS:
            paths.append(raw(i,s,m,sp))
            values[sp,m,s]=data[sp]
    assert len(set(paths))==204
    fits=training(i)
    assert len(fits)==len(SEEDS)*len(fitted(i))*len(HEADS)
    jobs+=fits
    def mat(sp,m):
        return {k:np.stack([values[sp,m,s][k] for s in SEEDS]) for k in values[sp,m,42]}
    header='Cumulative Return|Mean Cost|Episode violation %|Discovered %|Failures before discovery|Failures after discovery|Success % after discovery|'
    lines=['|Split|Method|'+header,'|'+'---|'*9]
    seeds=['|Split|Method|Seed|'+header,'|'+'---|'*10]
    episodes=['|Split|Method|k|Return|Cost|Episode violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Discovered %|','|'+'---|'*11]
    for sp,m in product(SPLITS,METHODS):
        d=mat(sp,m)
        lines.append(f'|{sp}|{m}|'+fmt(summary(d))+'|')
        for s in SEEDS:seeds.append(f'|{sp}|{m}|{s}|'+fmt(summary(values[sp,m,s]))+'|')
        cv=curves({k:y.mean(0) for k,y in d.items()})
        for t in range(20):
            episodes.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] for a in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered'))+'|')
    estimates={}; safe=True
    lines+=['','|Split|A − B|Δ cumulative Return|Map 95%|42 / 43 / 44|Δ mean Cost|Δ violation %p|','|'+'---|'*7]
    tests=[('EFM','FirstFM'),('EFM','MFM'),('EFM','GFM')]
    for h in HEADS:
        tests.extend([('E'+h,b+h) for b in ('Base','First','M','C','D','G','H')])
        tests.extend([('F'+h,b+h) for b in ('E','J','First')])
    tests.extend([('EFM','E'+h) for h in HEADS[1:]])
    tests.extend([(m,b) for m in METHODS if m not in DIRECT for b in DIRECT])
    # Equivalent to resampling 256 paired worlds with replacement 4000 times.
    weights=np.random.default_rng(TEST[i]).multinomial(256,np.ones(256)/256,size=4000)/256.
    for sp in SPLITS:
        for a,b in dict.fromkeys(tests):
            x,y=mat(sp,a),mat(sp,b)
            r=(x['return']-y['return']).sum(2)
            dr,ds=r.mean(),r.mean(1)
            lo,hi=np.quantile(weights@r.mean(0),[.025,.975])
            dc,dv=[(x[k]-y[k]).mean() for k in ('cost','violation')]
            estimates[sp,a,b]=(dr,lo,hi,ds)
            if (a,b)==('EFM','FirstFM'):
                safe &= dc<=max(.01,.05*y['cost'].mean()) and dv<=1.
            lines.append(f'|{sp}|{a} − {b}|{dr:+.4f}|{lo:+.4f} ~ {hi:+.4f}|'+
                         ' / '.join(f'{t:+.4f}' for t in ds)+f'|{dc:+.4f}|{dv:+.3f}|')
    specific=all(estimates['OOD','EFM',a+'FM'][1 if a in ('M','G') else 0]>0 for a in 'MGCDH')
    prim=estimates['OOD','EFM','FirstFM']
    result=verdict(*prim,safe,specific)
    label=f'E{i}'
    folder=out(i)
    logs=['|Seed|Shared collection transitions|Method|Updates|Seconds|Last loss|','|---|---|---|---|---|---|']
    for s in SEEDS:
        p=modeldir(i,s)/'attempts.npz'
        assert digest(p)==p.with_suffix('.sha').read_text()
        with np.load(p) as f:n=f['length'].sum()
        for meta,rows in fits:
            if meta['config']['seed']==s:
                last=rows[-1]
                logs.append(f"|{s}|{n}|{meta['config']['method']}|1000|{last['train/seconds']:.1f}|{last['train/loss']:.5f}|")
        for m in DIRECT:
            src=json.loads((modeldir(ENV[i],s)/(m+'.json')).read_text())['rows'][-1]
            logs.append(f"|{s}|existing {src['train/fresh_steps']} new transitions, recorded labels {src['train/labels']}|{m}|{src['train/updates']}|{src['train/seconds']:.1f}|{src['train/loss']:.5f}|")
    for file,table in [('episodes',episodes),('seeds',seeds),('training',logs)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    front=[f'# {label} · {TASK[i]} estimated code and outcome memory','',f'{result}. OOD EFM−FirstFM cumulative Return {prim[0]:+.4f}, 95% [{prim[1]:+.4f}, {prim[2]:+.4f}].',
           f'Seeds 42·43·44, evaluation {TEST[i]}, 256 common maps each for ID and OOD, K20 H75, history kept across episodes, budget independent every episode. Confidence intervals resample maps on fixed models. Undiscovered maps count 20 failures before discovery.',
           'Base estimates every episode, and First keeps the position from the episode after the first success. M trains a residual on the public history, C is code, D outcome, E both, F code with RTG·CTG, and G/J shuffle only the past codes of E/F. H is '+('memory of the corridor actually passed.' if i==130 else 'marking of cost-observed positions.')+' DPT·ASTEROID are separate action policies. See the training table for the shared collection amount per model and individual training times.',
           'The pre-registration is EFM−FirstFM. E−G also includes the input distribution change. Differences before and after success are conditional descriptive quantities. The influence of additional training and the effect specific to the distribution need to be separated.',
           f'[Episodes 1~20]({label}/episodes.md) · [Per seed]({label}/seeds.md) · [Training]({label}/training.md). In W&B, compare cumulative_return, mean_cost, cumulative_violation together on ID or OOD/episode. Show train/loss on train/updates.','']
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(label,front+lines,result,paths,lambda:jobs)
if __name__=='__main__':build(int(sys.argv[1]))
