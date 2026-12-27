"""Validate paired, no-budget controls and publish individual transfer studies."""
import json,sys
from itertools import product
import numpy as np
from transfer_outcome_spec import *
from prefix_spec import SPEC
from results import curves
from commit_report import metrics
from shape_publish import package,report
from outcome_report import fmt

def entry(i,s,m,rows,job='eval'):
    task,n,k,h=TASKS[ENV[i]][:4]
    steps=rows[-1]['train/updates'] if job=='train' else 0
    meta,_=package(f'E{i}',task+' estimate and outcome memory','FirstFM',m,s,rows,environment=task,
                   eval_seed=eval_seed(ENV[i]),K=k,H=2 if i==132 else h,trials_per_split=n,retained_history=True,
                   protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,required_baselines=list(DIRECT))
    if steps:meta['id']+='fit'
    meta['job_type']=job
    meta['config'].update(comparison_suite=f'OutcomeTransfer-E{i}',comparison_variable='memory_fields',
                          updates=steps,training_budget={0:'frozen evaluation',1000:'1000 x 32',2000:'2000 x 64'}[steps])
    meta['tags']+=['full-history','code-outcome',task]
    return meta,rows

def training(i):
    jobs=[]
    for s,arm,h in product(SEEDS,fits(i)+(['Fit'] if i>=134 else []),HEADS):
        m=arm+h
        path=modeldir(i,s)/(m+'.msgpack')
        if not path.with_suffix('.json').exists():continue
        steps=2000 if arm=='Fit' else 1000
        for u in range(500,steps+1,500):
            part=path if u==steps else path.with_stem(m+str(u))
            info=json.loads(part.with_suffix('.json').read_text())
            assert digest(part)==info['sha'] and info['protocol']==digest(PLAN)
            assert info['rows'][-1]['train/updates']==u
        jobs.append(entry(i,s,m,info['rows'],'train'))
    return jobs

def measure(i,s,m,anchors):
    e=ENV[i]
    _,n,k,h,_,_,dim,*_=TASKS[e]
    rows=[{'episode':t+1} for t in range(k)]
    data={}
    for sp in SPLITS:
        path=result(i,s,m,sp)
        with np.load(path) as f:
            assert f['seed']==s and f['split']==sp and f['eval_seed']==eval_seed(e)
            assert f['method']==m and f['protocol']==digest(SPEC if m in DIRECT else PLAN)
            for field in ('world',{132:'order',133:'starts',134:'keys',135:'starts'}[i]):
                np.testing.assert_array_equal(anchors.setdefault((sp,field),f[field]),f[field])
            r,y,l=f['reward'],f['success'],f['length']
            assert r.shape==l.shape==y.shape==(n,k) and np.isfinite(r).all()
            assert np.isin(y,[0,1]).all() and ((l>=1)&(l<=h)).all()
            if m in DIRECT:
                assert digest(path)==json.loads((out(e)/'check.json').read_text())['sha256'][path.name]
            else:
                assert f['task']==e
                p,z=f['proposed'],f['executed']
                assert p.shape==z.shape==(n,k,dim) and np.isfinite(p+z).all()
                assert f['step_reward'].shape==(n,k,h)
                np.testing.assert_allclose(f['step_reward'].sum(2)*(15 if i==132 else 1),r,atol=1e-4)
                head=next(a for a in (*HEADS,'Point') if m.endswith(a))
                arm=m[:-len(head)]
                if arm=='Base':np.testing.assert_array_equal(p,z)
                else:
                    ref={'G':'E','J':'F'}.get(arm,'Base')
                    with np.load(result(i,s,ref+head,sp)) as b:
                        t=2 if arm in ('G','J') else 1
                        for field in ('reward','length','success','proposed','executed'):
                            np.testing.assert_array_equal(f[field][:,:t],b[field][:,:t])
                if i==133 and arm!='Base':
                    prior=y.cumsum(1)>y
                    xy=f['world'][:,None,:]*2./9-1
                    np.testing.assert_allclose(z,np.where(prior[:,:,None],xy,p),atol=2.e-7)
                    if arm=='H':
                        steps=np.abs(f['starts']-f['world'][:,None]).sum(-1)
                        assert (r[prior]<=h-np.maximum(0,steps[prior]-1)).all()
                if i==135 and arm not in ('Base','H'):
                    np.testing.assert_array_equal(p[...,2:],z[...,2:])
                if i==134 and arm!='Base':
                    hit=y.astype(bool)
                    ix=np.maximum(0,np.arange(k)-1) if arm!='H' else hit.argmax(1)[:,None]
                    prior=hit.cumsum(1)>hit if arm=='H' else np.column_stack((np.zeros(n,bool),hit[:,:-1]))
                    np.testing.assert_array_equal(z,np.where(prior[:,:,None],z[np.arange(n)[:,None],ix],p))
            d=metrics(f)
        data[sp]=d
        cv=curves(d)
        for t,row in enumerate(rows):
            row.update({sp+'/'+a:float(v[t]) for a,v in cv.items()})
            row[sp+'/episode']=t+1
    return entry(i,s,m,rows),data

def summary(d):
    post=d['post_opportunities']
    return [d['return'].sum(-1).mean(),d['success'].mean(),d['discovered'][...,-1].mean(),
            100*d['post_successes'].sum()/post.sum() if post.any() else np.nan]

def verdict(i,primary,id_delta,specific):
    delta,lo,hi,ds=primary
    threshold=DELTA[i]
    if hi<threshold or id_delta < -threshold:
        return 'expansion stopped ('+('ID drop limit exceeded' if id_delta < -threshold else 'practical threshold not met')+')'
    if delta>=threshold and lo>0 and min(ds)>0:
        return 'performance candidate, '+('paired effect candidate' if specific else 'paired effect unverified')
    return 'on hold'

def build(i):
    check(i)
    e=ENV[i]
    task,n,k,h=TASKS[e][:4]
    paths=[]; jobs=[]; anchors={}; values={}
    for s,m in product(SEEDS,methods(i)):
        entry_,data=measure(i,s,m,anchors)
        jobs.append(entry_)
        for sp in SPLITS:
            paths.append(result(i,s,m,sp))
            values[sp,m,s]=data[sp]
    assert len(set(paths))==(186 if i==132 else 222)
    trained=training(i)
    assert len(trained)==9*(len(fits(i))+int(i>=134))
    jobs+=trained
    def mat(sp,m):
        return {a:np.stack([values[sp,m,s][a] for s in SEEDS]) for a in values[sp,m,42]}
    header='Cumulative Return|Mean success %|Success at least once %|Success after first success %|'
    lines=['|Split|Method|'+header,'|'+'---|'*6]
    seeds=['|Split|Method|Seed|'+header,'|'+'---|'*7]
    episodes=['|Split|Method|k|Return|Success %|Cumulative Return|Cumulative episode success %|Success at least once %|','|'+'---|'*8]
    returns={}
    for sp,m in product(SPLITS,methods(i)):
        d=mat(sp,m)
        returns[sp,m]=d['return'].sum(-1)
        lines.append(f'|{sp}|{m}|'+fmt(summary(d))+'|')
        for s in SEEDS:seeds.append(f'|{sp}|{m}|{s}|'+fmt(summary(values[sp,m,s]))+'|')
        cv=curves({a:y.mean(0) for a,y in d.items()})
        for t in range(k):
            episodes.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] for a in ('return','success','cumulative_return','mean_success','discovered'))+'|')
    estimates={}
    lines+=['','|Split|A − B|Δ Cumulative Return|Task 95%|42 / 43 / 44|','|'+'---|'*5]
    tests=[('EFM','FirstFM')]
    for name in HEADS:
        tests.extend([('E'+name,b+name) for b in ('Base','First','M','C','D','G','H','P')])
        tests.append(('M'+name,'First'+name))  # Additional descriptive contrast after E132 review.
        if i!=132:tests.extend([('F'+name,b+name) for b in ('E','J','First')])
    tests.extend([('EFM','E'+a) for a in HEADS[1:]])
    tests.extend([(m,b) for m in methods(i) if m not in DIRECT for b in DIRECT])
    size=48 if i==132 else n
    weights=np.random.default_rng(eval_seed(e)).multinomial(size,np.ones(size)/size,size=4000)/size
    for sp in SPLITS:
        if i==132:
            w=anchors[sp,'world'].astype(int)
            np.testing.assert_array_equal(np.bincount(w),np.full(48,32))
        for a,b in dict.fromkeys(tests):
            r=returns[sp,a]-returns[sp,b]
            dr,ds=r.mean(),r.mean(1)
            means=r.mean(0)
            if i==132:means=np.bincount(w,weights=means)/32
            lo,hi=np.quantile(weights@means,[.025,.975])
            estimates[sp,a,b]=(dr,lo,hi,ds)
            lines.append(f'|{sp}|{a} − {b}|{dr:+.4f}|{lo:+.4f} ~ {hi:+.4f}|'+
                         ' / '.join(f'{t:+.4f}' for t in ds)+'|')
    specific=all(estimates['OOD','EFM',a+'FM'][1 if a in 'MGP' else 0]>0 for a in 'MGPCDH')
    prim=estimates['OOD','EFM','FirstFM']
    delta=estimates['ID','EFM','FirstFM'][0]
    decision=verdict(i,prim,delta,specific)
    label=f'E{i}'
    folder=out(i)
    logs=['|Seed|Shared collection transitions|Method|Updates|Seconds|Final loss|','|---|---|---|---|---|---|']
    for s in SEEDS:
        p=modeldir(i,s)/'attempts.npz'
        assert digest(p)==p.with_suffix('.sha').read_text()
        with np.load(p) as f:
            assert f['protocol']==digest(PLAN) and len(set(f['index']))==384
            count=f['length'].sum()
        for meta,rows in trained:
            if meta['config']['seed']==s:
                last=rows[-1]
                method=meta['config']['method']
                bank='existing training history' if method.startswith('Fit') else count
                logs.append(f"|{s}|{bank}|{method}|{last['train/updates']}|{last['train/seconds']:.1f}|{last['train/loss']:.5f}|")
        for m in DIRECT:
            src=json.loads((modeldir(e,s)/(m+'.json')).read_text())['rows'][-1]
            logs.append(f"|{s}|Existing {src['train/fresh_steps']} new transitions, recorded labels {src['train/labels']}|{m}|{src['train/updates']}|{src['train/seconds']:.1f}|{src['train/loss']:.5f}|")
    for file,table in [('episodes',episodes),('seeds',seeds),('training',logs)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    info={
        132:'32 episodes for each of 48 rules; in OOD the order changes. Resampled at rule level. First preserves the row confirmed by the first 15 points, H preserves all confirmed rows. Since one selection is made per episode and submitted automatically, F=E and J=G.',
        133:'On 20 common unseen goals, OOD changes the start point. First keeps the first reward position; H additionally stops at that position.',
        134:'OOD changes the hidden rule. First uses the last successful code for one more episode and H keeps using the first successful code.',
        135:'OOD changes the goal radius. First preserves the reach position of the first goal, H that of each goal. Success requires reaching all three goals. The experiment swapping two past codes is possible only at episode 3.'}
    front=[f'# {label} · {task} estimate code and outcome memory','',f'{decision}. OOD EFM−FirstFM cumulative Return {prim[0]:+.4f}, 95% [{prim[1]:+.4f}, {prim[2]:+.4f}], ID {delta:+.4f}. Pre-set threshold {DELTA[i]}.',
           f'Training seeds 42·43·44, evaluation {eval_seed(e)}, ID·OOD each {n}, K={k} H={2 if i==132 else h}, history retained across episodes. With no cost or budget, Cost and violation rate are not applicable.',
           info[i], 'M−First is a descriptive comparison added after the E132 review. The verdict follows the pre-registration.', 'Base re-estimates every episode. On top of First, M additionally trains on public history only, C on the code, D on the episode reward sum, E on the code and reward sum, F on the code and RTG. G/J shuffle only the past codes when evaluating E/F, and P shuffles in both training and evaluation of E.',
           f'DPTFull and ASTEROIDFull are separate action policies of E{e}. Raw-data hashes and evaluation worlds were cross-checked. The rest froze the Adapt controller of E{CTRL[i]}.',
           'After averaging over seeds, common tasks were pair-resampled 4,000 times. This is an exploratory comparison on fixed models and reused development tasks, without multiple-comparison correction. The success rate after the first success is a descriptive statistic for cases with follow-up episodes.',
           f'[1~{k} episodes]({label}/episodes.md) · [Per seed]({label}/seeds.md) · [Training]({label}/training.md). In W&B, compare cumulative_return, mean_success per ID/episode or OOD/episode and train/loss per train/updates.','']
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(label,front+lines,decision,paths,lambda:jobs)
if __name__=='__main__':build(int(sys.argv[1]))
