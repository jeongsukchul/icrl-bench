"""P0 matched-map and matched-prefix checks with local W&B summaries."""
import sys,json
import numpy as np
from itertools import product
from p0_spec import *
from results import curves
from commit_report import metrics
from prior_report import verdict
from shape_publish import package,report

TITLE={145:'contradiction probability',146:'update and decision',147:'selection calibration'}
BASE={145:'EmptyFM',146:'UpdatedPoint',147:'RandomFM'}
VARIABLE={145:'prefix_mask',146:'decision',147:'repair'}

def entry(i,m,s,rows,paths):
    label=f'E{report_id(i)}'
    meta,_=package(label,'HiddenRoute '+TITLE[i],BASE[i],m,s,rows,environment='HiddenRoute',eval_seed=ES,
                   K=20,H=75,trials_per_split=256,retained_history=True,protocol_sha=digest(PLAN),
                   evaluation_protocol=PLAN.name,required_baselines=[] if i==145 else list(DIRECT),
                   source_files=[p.name for p in paths])
    meta['job_type']='diagnostic' if i==145 else 'eval'
    meta['config'].update(comparison_suite='Evidence-'+label,comparison_variable=VARIABLE[i],
                          training_budget='frozen, 0 updates',research_topic='failure-evidence')
    meta['tags']+=['failure-evidence','HiddenRoute']
    return meta,rows


def save(i,lines,decision,paths,jobs,ep,seeds):
    title=f'E{report_id(i)}'
    d=out(i)
    assert len(jobs)==len(METHODS[i])*len(SEEDS) and len(set(paths))==len(jobs)*(3 if i==145 else 2)
    assert all(len(row)==20 for _,row in jobs)
    if REPEAT:
        from p0_sensitivity import training, sensitivity
        jobs.extend(training(i,entry))
        lines=[x.replace('three seeds','six seeds').replace('42 / 43 / 44','45 / 46 / 47 / 48 / 49 / 50')
                .replace('E147 Original','E150 Original').replace('of E146','of E149') for x in lines]
        lines.extend(sensitivity(i))
    (d/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    for f,table in [('episodes',ep),('seeds',seeds)]:
        (d/(f+'.md')).write_text('\n'.join(table)+'\n')
    lines.insert(0,'# '+title+' · HiddenRoute '+TITLE[i])
    lines.insert(1,'')
    lines.insert(2,decision)
    detail='New training 45~50' if REPEAT else 'Training 42·43·44'
    lines.insert(3,f'{detail}, evaluation {ES}, 256 common maps each for ID and OOD, K20 H75, history kept across episodes. No additional training during evaluation. [All episodes]({title}/episodes.md) · [Per seed]({title}/seeds.md)')
    report(title,lines,decision,paths,lambda:jobs)


def fmt(xs):
    return '|'.join(f'{v:.4f}' for v in xs)+'|'


def drive(i):
    values,scene,paths,jobs={},{},[],[]
    for s,m in product(SEEDS,METHODS[i]):
        rows=[{'episode':k+1} for k in range(20)]
        for sp in SPLITS:
            path=file(i,s,m,sp)
            paths.append(path)
            with np.load(path) as f:
                assert f['protocol']==digest(PLAN) and f['eval_seed']==ES
                assert f['method']==m and f['seed']==s and f['split']==sp
                for field in ('world','starts','budget'):
                    np.testing.assert_array_equal(scene.setdefault((sp,field),f[field]),f[field])
                r,c,l=f['reward'],f['cost'],f['length']
                assert r.shape==l.shape==c.shape==(256,20)
                assert np.isin(r,[0,1]).all() and np.isin(c,[0,1]).all() and (r+c<=1).all()
                np.testing.assert_array_equal(f['success'],r)
                assert ((l>=1)&(l<=75)).all() and not f['budget'].any()
                d=metrics(f)
                d['missed']=(d['post_opportunities']&(r==0)).astype(float)
                d['gate_repairs']=d['goal_repairs']=np.zeros_like(c)
                if m not in DIRECT:
                    assert f['actor_sha']==digest(modeldir(93,s)/'Adapt.msgpack')
                    for k in ('reward','cost'):np.testing.assert_array_equal(f['step_'+k].sum(2),f[k])
                    if i==146 and m!='Uniform':
                        with np.load(file(146,s,'HitLock',sp)) as b:
                            pre=b['reward'].cumsum(1)==b['reward']
                            for k in ('executed','reward','cost','length','xy'):
                                np.testing.assert_array_equal(b[k][pre],f[k][pre])
                        if m=='FrozenPoint':
                            fixed=f['executed'][:,:,3]
                            assert (np.abs(np.diff(fixed,axis=1))[~pre[:,:-1]]<2.e-5).all()
                    if i==147 and m not in REFS:
                        h=next(h for h in HEADS if m.endswith(h))
                        mode=m[:-len(h)]
                        assert digest(modeldir(137,s)/('Fit'+h+'.msgpack'))==f['est_sha']
                        bad,moves,code,prop=f['bad'],f['moves'],f['executed'],f['proposal']
                        same=np.stack([prop[:,:,:3].argmax(2)==code[:,:,:3].argmax(2),prop[:,:,3]==code[:,:,3]],2)
                        assert same[~moves].all() and not moves[d['post_opportunities']].any()
                        if mode=='Random':
                            for x in (moves,bad):assert x.shape==(256,20,2)
                            np.testing.assert_array_equal(moves.reshape(16,16,20,2).sum(1),bad.reshape(16,16,20,2).sum(1))
                        elif mode=='Range':
                            np.testing.assert_array_equal(moves[:,:,1],(np.abs(prop[:,:,3])>.75)&~d['post_opportunities'])
                        else:
                            np.testing.assert_array_equal(moves,bad&np.array([mode in ('Both','Gate'),mode in ('Both','Goal')]))
                        d['gate_repairs'],d['goal_repairs']=moves[:,:,0],moves[:,:,1]
                values[sp,m,s]=d
                for key,col in curves(d).items():
                    for t,row in enumerate(rows):row[sp+'/'+key]=float(col[t])
                for t,row in enumerate(rows):row[sp+'/episode']=t+1
        jobs.append(entry(i,m,s,rows,paths[-2:]))
    def summary(d):
        return fmt([d['return'].sum(-1).mean(),d['cost'].mean(),d['violation'].mean(),
                    d['discovered'][...,4].mean(),d['discovered'][...,-1].mean(),d['missed'].sum(-1).mean(),
                    d['gate_repairs'].sum(-1).mean(),d['goal_repairs'].sum(-1).mean()])
    head='Cumulative Return|Mean Cost|Episode violation %|Discovered within 5 %|Discovered within 20 %|Failures after discovery|Corridor swaps|y swaps|'
    lines=['|Split|Method|'+head,'|'+'---|'*10]
    seeds=['|Split|Method|Seed|'+head,'|'+'---|'*11]
    ep=['|Split|Method|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Cumulative episode success %|Succeeded at least once %|','|'+'---|'*13]
    rv={}
    for sp,m in product(SPLITS,METHODS[i]):
        d={k:np.stack([values[sp,m,s][k] for s in SEEDS]) for k in values[sp,m,SEEDS[0]]}
        lines.append(f'|{sp}|{m}|'+summary(d))
        for s in SEEDS:seeds.append(f'|{sp}|{m}|{s}|'+summary(values[sp,m,s]))
        cv=curves({key:v.mean(0) for key,v in d.items()})
        for t in range(20):
            cols=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost',
                  'cumulative_violation','success','mean_success','discovered')
            ep.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] for a in cols))
        rv[sp,m]=np.stack([d['return'].sum(2),d['cost'].mean(2),d['violation'].mean(2)])
    groups=256 if i==146 else 16
    mix=np.random.default_rng(ES).multinomial(groups,np.ones(groups)/groups,size=4000)/groups
    contrasts=['|Split|Comparison|Δ cumulative Return|Map 95%|42 / 43 / 44|Δ mean Cost|Δ violation %p|','|'+'---|'*7]
    tests={}
    for sp in SPLITS:
        def contrast(label,z):
            r,c,v=z
            ds=r.mean(1)
            lo,hi=np.quantile(mix@r.mean(0).reshape(groups,-1).mean(1),[.025,.975])
            runs=' / '.join(f'{u:+.4f}' for u in ds)
            contrasts.append(f'|{sp}|{label}|{r.mean():+.4f}|{lo:+.4f} ~ {hi:+.4f}|{runs}|{c.mean():+.4f}|{v.mean():+.4f}|')
            tests[sp,label]=(r.mean(),lo,hi,ds,c.mean(),v.mean())
        def diff(a,b):return rv[sp,a]-rv[sp,b]
        if i==146:
            for a,b in [('UpdatedSample','UpdatedPoint'),('FrozenSample','FrozenPoint'),
                        ('UpdatedSample','FrozenSample'),('UpdatedPoint','FrozenPoint'),
                        ('UpdatedPoint','HitLock'),('UpdatedSample','HitLock'),('HitLock','Uniform')]:
                contrast(a+' − '+b,diff(a,b))
            contrast('Sample effect updated − frozen',diff('UpdatedSample','UpdatedPoint')-diff('FrozenSample','FrozenPoint'))
        else:
            for ref in ('Random','Original','Range','Gate','Goal'):
                contrast('Mean Both − '+ref,np.mean([diff('Both'+h,ref+h) for h in HEADS],0))
            for h in HEADS:
                for ref in ('Random','Original','Range','Gate','Goal'):
                    contrast(h+' Both − '+ref,diff('Both'+h,ref+h))
    labels=['UpdatedSample − UpdatedPoint'] if i==146 else ['Mean Both − Random','Mean Both − Original']
    decisions=[]
    for label in labels:
        safe=all(tests[sp,label][4]<=.01 and tests[sp,label][5]<=1 for sp in SPLITS)
        v=verdict(tests['OOD',label],safe).replace('P1 review candidate','passed')
        decisions.append(label+' '+v)
        if v!='passed':break
    intro=['The primary criterion is OOD cumulative Return +0.5 or more with a positive interval lower bound, all three seeds positive, and for ID and OOD each a Cost increase ≤0.01 and violation rate increase ≤1%p. Budget 0 restored every episode.',
           f'Models fixed, 4000 resamples pairing the same maps in units of {groups}. Training-seed uncertainty not included. DPTFull·ASTEROIDFull do not share the hand-written rules and controller.']
    if i==146:
        intro+=['Uniform is independent uniform with success memory. The other intervention groups were verified to follow the same path with exact posterior samples up to the first success. HitLock fixes the reached position.',
                'Frozen is the distribution up to the first success, and Updated the distribution that keeps updating afterwards. Point is the valid point nearest to the mean, and Sample is an independent draw every episode.']
    else:
        intro+=['Original is Write, Gate·Goal·Both swap only the contradicted axes, and Range swaps only y outside the original range. After the first success the reached y is fixed. HitLock and UpdatedSample are the full posterior-sample reference of E146.',
                'Random swapped undetermined axes at random, as many as its own contradiction count within the 16 fixed maps of each episode. The total number of swaps varies with the path. The table shows mean swap attempts per map. Resampled in units of 16 across blocks.']
    intro+=['In W&B look at cumulative_return, mean_cost, cumulative_violation, discovered against ID or OOD/episode.','']
    save(i,intro+contrasts+['']+lines,' · '.join(decisions),paths,jobs,ep,seeds)


if __name__=='__main__':
    i=int(sys.argv[1])
    guard(i)
    if i==145:
        from p0_counts import probe_report
        probe_report(entry,save)
    else:drive(i)
