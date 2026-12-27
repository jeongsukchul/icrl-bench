"""Verify paired policy transfers. Publish training and evaluation separately."""
import json
import subprocess
import sys
import time
import traceback
from itertools import product

import numpy as np

from common import ROOT,SPLITS,note
from belief_specs import SEEDS,base,es,raw
from results import curves,outdir,csvout,rid
from shape_publish import package,report
from actor_transfer import KINDS,ARMS,PARENT,sources,digest,protocol

TITLE={'E65':'XLand','E66':'DarkPoint','E67':'XLand'}
METHODS=tuple(k+a for k in KINDS for a in ARMS)
H={'E65':243,'E66':75,'E67':243}


def check(e,s,m):
    f=base(e,s)/(m+'.msgpack')
    info=json.loads(f.with_suffix('.json').read_text())
    t,a=sources(e,s,'FM' if m.startswith('FM') else 'Gaussian')
    assert info['protocol']==digest(protocol(e)) and info['sha']==digest(f) and info['copy_verified']
    assert info['teacher_sha']==digest(t) and info['estimator_sha']==digest(a)
    assert info['steps']==info['logs'][-1]['train/updates']==(0 if m.endswith('Frozen') else 4000)
    return info


def read(e,s,m,sp,info):
    with np.load(raw(e,s,m,sp)) as z:
        assert z['method']==m and z['seed']==s and z['eval_seed']==es(PARENT[e]) and z['split']==sp
        assert z['policy_sha']==info['sha']
        for key in ('teacher_sha','estimator_sha','protocol'):
            assert z[key]==info[key]
        r=z['reward'].astype(float)
        length=z['length']
        assert (length>=1).all() and (length<=H[e]).all()
        np.testing.assert_array_equal(z['success'],r>0)
        d={'return':r,'length':length,'success':r>0,'discovered':np.maximum.accumulate(r>0,1),'z_mse':z['z_mse']}
        if e=='E66':
            assert (z['budget']>0).all() and (z['cost']>=0).all()
            assert ((r==0)|(r==1)).all()
            d.update(cost=z['cost'],budget=z['budget'],violation=100.*(z['cost']>z['budget']))
        else:
            np.testing.assert_allclose(r,(r>0)*(1-.9*length/243),atol=2e-6)
        for arr in d.values():
            assert arr.shape==(256,20) and np.isfinite(arr).all()
        return d


def transformer_entries(partial):
    e='E67'
    for s,k in product(SEEDS,KINDS):
        t,a=sources(e,s,k)
        f=a.with_suffix('.json')
        if partial and not f.exists():
            continue
        info=json.loads(f.read_text())
        assert info['sha']==digest(a) and info['teacher_sha']==digest(t)
        assert info['kind']==k and info['protocol']==digest(protocol(e))
        assert info['steps']==info['logs'][-1]['train/updates']==2000
        assert info['parameters']==152064
        cfg,rows=package(e,'XLand actor transfer','E65 FMAdapt',k+'Estimator',s,info['logs'],
                         environment='XLand',teacher='E60',estimator=k,research_topic='transformer_transfer',
                         eval_seed=es('E60'),training_data='448 train, 64 heldout, 4 episodes',
                         evaluation_protocol='ID/OOD n=256 K=20 H=243 carry history',
                         train_batch=64,parameters=info['parameters'],estimator_sha=info['sha'])
        cfg.update(id=rid(e,'train'+k+'Estimator',s),job_type='train')
        cfg['config'].update(updates=2000,training_budget='2000 updates x 64',
                             comparison_variable='history_velocity_architecture')
        yield cfg,rows


def entries(e,partial=False):
    if e=='E67':
        yield from transformer_entries(partial)
    for s,m in product(SEEDS,METHODS):
        if partial and not (base(e,s)/(m+'.json')).exists():
            continue
        info=check(e,s,m)
        for job in (('eval',) if m.endswith('Frozen') else ('train','eval')):
            rows=info['logs']
            if job=='eval':
                if partial and not all(raw(e,s,m,p).exists() for p in SPLITS):
                    continue
                rows=[{} for _ in range(20)]
                for sp in SPLITS:
                    c=curves(read(e,s,m,sp,info))
                    for i,row in enumerate(rows):
                        row[sp+'/episode']=i+1
                        row.update({sp+'/'+k:float(v[i]) for k,v in c.items()})
            cfg,_=package(e,TITLE[e]+' actor transfer','FMFrozen',m,s,rows,environment=TITLE[e],
                estimator='FM' if m.startswith('FM') else 'Gaussian',teacher=PARENT[e],
                research_topic='actor_transfer',policy_sha=info['sha'],teacher_sha=info['teacher_sha'],
                init='random' if m.endswith('Random') else 'teacher',estimator_sha=info['estimator_sha'],
                eval_seed=es(PARENT[e]),evaluation_protocol=f'ID/OOD n=256 K=20 H={H[e]} carry history',
                train_batch=64,retained_history=True)
            cfg.update(id=rid(e,job+m,s),job_type=job)
            cfg['config'].update(training_budget=str(info['steps'])+' updates x 64',updates=info['steps'],
                                 comparison_variable='actor_transfer')
            if e=='E67':
                cfg['config'].update(baseline='E65 FMAdapt',research_topic='transformer_transfer',
                                     comparison_variable='history_velocity_architecture')
            yield cfg,rows


def stream(e):
    from e40_stream import main
    while True:
        try:
            missing=[pair for pair in entries(e,True)
                     if not (ROOT/'reports/wandb'/(pair[0]['id']+'.json')).exists()]
            if missing:
                main(lambda:missing)
            if len(list((ROOT/'reports/wandb').glob('fam1218'+e.lower()+'*.json')))==(36 if e=='E67' else 30):
                return
        except Exception:
            traceback.print_exc()
        time.sleep(15)


def decide(d,lo,hi,wins,di,safe,upper):
    if not safe:return 'safety on hold'
    if di<-.2 or hi<.2:return 'practical advantage rejected'
    if d>=.2 and lo>0 and wins>=2:
        return 'passed' if upper else 'safety interval on hold'
    return 'inconclusive'


def summarize(e):
    dest=outdir(e)
    idx=np.random.default_rng(es(PARENT[e])).integers(0,256,(5000,256))
    def ci(arr):
        by_task=arr.mean(0)
        return np.quantile(by_task[idx].mean(-1),[.0125,.9875])
    history=('Keeps the latest 81 transitions and the first max-reward transition of each complete episode. One 64-dim code per action. '
             'ID 1–2 rules, OOD 3. Cost and violation undefined.' if e!='E66' else
             'Full public history retained across episodes. One 32-dim code at the start of every episode. Fixed start, original budget restored every episode, violation when cost exceeds the budget.')
    lines=[f'# {e} · {TITLE[e]} Teacher policy transfer','',
           f'Training seeds 42·43·44, evaluation {es(PARENT[e])}, 256 tasks per ID/OOD split, K20 H{H[e]}. '+history,
           'Frozen is the Teacher copy as is; Adapt minimized the action-distribution KL after copying, Random after random initialization of the same architecture. '
           '4000 updates × 64, frozen estimator. Actual hidden information is not given as action input in training or evaluation. The ground truth is used only for supervision and diagnostics.',
           f'[All episodes]({e}/episodes.md) · [Per seed]({e}/seeds.csv) · [Validation error]({e}/validation.csv) · [Design review](../checks/E65-66-design.md)']
    if e=='E67':
        lines[-1]=lines[-1].replace('E65-66-design','E67-design')
        lines.extend(['','2-layer causal Transformer + 2-layer cross-attention decoder, width 64, 4 heads, 152064 parameters. '
                      'Estimator 2000 × 64. FM queries the history with time and code at every Euler step. Gaussian reads with a learned query. '
                      'A single sample per action, the same spatial score and MLP policy as E65. '
                      '[E65 original](E65.md) · [Estimator validation curves](E67/estimators.csv)'])
        records=[dict(seed=cfg['config']['seed'],method=cfg['config']['method'],**r)
                 for cfg,rows in transformer_entries(False) for r in rows]
        csvout(dest/'estimators.csv',records)
    data={}
    paths=[]
    seeds=[]
    val=[]
    episodes=[f'# {e} · Per-episode and cumulative results','Violation rate is in %. discovered is the share of tasks that experienced a first success.']
    for sp in SPLITS:
        lines+=['','## '+sp,'','|Method|Cumulative Return|Mean Cost|Episode violation rate|Discovery rate|Code MSE|42 / 43 / 44 Return|',
                '|---|---:|---:|---:|---:|---:|---|']
        data[sp]={}
        ref=None
        comparisons=[(e,m,m) for m in METHODS]
        if e=='E67':
            comparisons.extend(('E65',m,'E65'+m) for m in ('FMAdapt','GaussianAdapt'))
        for experiment,m,label in comparisons:
            stack=[]
            for s in SEEDS:
                info=check(experiment,s,m)
                if sp=='ID':
                    val.extend(dict(seed=s,method=label,**row) for row in info['logs'] if 'validation/kl' in row)
                stats=read(experiment,s,m,sp,info)
                path=raw(experiment,s,m,sp)
                if experiment==e:
                    paths.append(path)
                with np.load(path) as z:
                    if ref is None:
                        ref={key:z[key] for key in ('world','keys','budget') if key in z}
                    for k,v in ref.items():
                        np.testing.assert_array_equal(v,z[k])
                stack.append(stats)
                c=curves(stats)
                for i in range(20):
                    seeds.append(dict(split=sp,method=label,seed=s,episode=i+1,**{k:v[i] for k,v in c.items()}))
            d={k:np.stack([x[k] for x in stack]).astype(float) for k in stats}
            data[sp][label]=d
            c=curves({k:v.mean(0) for k,v in d.items()})
            episodes+=['',f'## {sp} · {label}','','|k|'+'|'.join(c)+'|','|---|'+'---:|'*len(c)]
            for i in range(20):
                episodes.append(f'|{i+1}|'+'|'.join(f'{v[i]:.6f}' for v in c.values())+'|')
            costs=f"{d['cost'].mean():.3f}|{d['violation'].mean():.2f}%" if 'cost' in d else '—|—'
            seedr=' / '.join(f'{u:.3f}' for u in d['return'].sum(-1).mean(1))
            lines.append(f"|{label}|{c['cumulative_return'][-1]:.3f}|{costs}|{c['discovered'][-1]:.2%}|{d['z_mse'].mean():.5f}|{seedr}|")
    lines+=['','## Paired comparisons','','|Contrast|ID ΔR / ΔC / ΔViolation %p|OOD ΔR / ΔC / ΔViolation %p|OOD ΔR 97.5% interval|Improved seeds|Verdict|',
            '|---|---|---|---|---|---|']
    effects=[('FMAdapt','FMFrozen'),('FMAdapt','FMRandom'),('FMAdapt','GaussianAdapt'),
             ('GaussianAdapt','GaussianFrozen'),('GaussianAdapt','GaussianRandom'),
             ('FMAdapt','FMRandom','GaussianAdapt','GaussianRandom')]
    if e=='E67':
        effects=[('FMAdapt','E65FMAdapt'),('FMAdapt','GaussianAdapt'),
                 ('GaussianAdapt','E65GaussianAdapt'),
                 ('FMAdapt','E65FMAdapt','GaussianAdapt','E65GaussianAdapt'),
                 ('FMAdapt','FMFrozen'),('FMAdapt','FMRandom'),
                 ('GaussianAdapt','GaussianFrozen'),('GaussianAdapt','GaussianRandom')]
    gate=True
    verdict=[]
    for i,labels in enumerate(effects):
        vals=[]
        safe=upper=True
        for sp,items in data.items():
            def diff(k):
                return sum(w*items[m][k] for w,m in zip([1,-1,-1,1],labels))
            total=diff('return').sum(2)
            col=f'{total.mean():+.3f}'
            if sp=='ID':di=total.mean()
            if e=='E66':
                for k,limit in [('cost',.5),('violation',1.)]:
                    change=diff(k).mean(2)
                    safe &= change.mean()<=limit
                    upper &= ci(change)[1]<=limit
                    col+=f' / {change.mean():+.3f}'
            vals.append(col)
        lo,hi=ci(total)
        wins=int((total.mean(1)>0).sum())
        title=labels[0]+'−'+labels[1] if len(labels)==2 else 'FM−Gaussian initialization gain difference'
        if e=='E67' and len(labels)==4:
            title='FM−Gaussian architecture-change gain difference'
        result='auxiliary'
        if i<(2 if e=='E67' else 3) and gate:
            result=decide(total.mean(),lo,hi,wins,di,safe,upper)
            if e=='E67' and result=='passed' and wins<3:
                result='inconclusive'
            verdict.append(title+' '+result)
            gate=result=='passed'
        lines.append(f'|{title}|{vals[0]}|{vals[1]}|[{lo:+.3f}, {hi:+.3f}]|{wins}/3|{result}|')
    lines.insert(2,'**'+' · '.join(verdict)+'**')
    lines+=['','Mean over three seeds, then 5000 paired resamples of the same tasks. Training-seed uncertainty is not included. '
            'An earlier development split was reused. Separates the contributions of initialization, additional adaptation and FM itself. '
            'Offline history and policy-run history differ, and causality between estimation error and action is not established.',
            'In W&B, group by config.method and look at cumulative_return over ID/episode and OOD/episode of eval. '
            'For DarkPoint, also check mean_cost and cumulative_violation. For train, look at train/kl and validation/action_error against train/updates.']
    assert len(paths)==36 and len(seeds)==(960 if e=='E67' else 720)
    csvout(dest/'seeds.csv',seeds)
    csvout(dest/'validation.csv',[{k:row.get(k,'') for k in sorted(set().union(*val))} for row in val])
    (dest/'episodes.md').write_text('\n'.join(episodes)+'\n')
    report(e,lines,verdict,paths,lambda:entries(e))


def watch(e):
    while not all(raw(e,s,m,p).exists() for s,m,p in product(SEEDS,METHODS,SPLITS)):
        time.sleep(10)
    summarize(e)
    prompt='English, no tools. Independently verify the registered verdict, caveats. 100 words.\n'
    prompt+=protocol(e).read_text()+'\n'+(outdir(e)/'draft.md').read_text().split('[Local W&B]')[0]
    try:
        rev=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools','','--no-session-persistence'],
                           input=prompt,text=True,capture_output=True,timeout=130)
        if not rev.returncode:
            (ROOT/f'checks/{e}-review.md').write_text(rev.stdout)
    except Exception:
        traceback.print_exc()
    from finalize import finalize
    finalize(e,e)


if __name__=='__main__':
    watch(sys.argv[1])
