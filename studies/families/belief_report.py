"""Checks, online monitoring of completed jobs, and paired per-task summaries."""
import json,sys,time,subprocess,traceback
from pathlib import Path
import numpy as np
from common import ROOT,REPO,note,SPLITS
from belief_specs import SPECS,SEEDS,fits,es,methods,base,raw,estimator
from results import curves,LINK,outdir,csvout,rid
from shape_publish import package,report
from reuse_spec import sha

def metrics(e,s,m,sp):
    path=raw(e,s,m,sp)
    _,n,k,h,*_=SPECS[e]
    with np.load(path) as z:
        assert z['split']==sp and z['seed']==s and z['method']==m and z['eval_seed']==es(e)
        assert z['policy_sha']==sha(base(e,s)/(m+'.msgpack'))
        assert z['protocol']==sha(outdir(e)/'registered.md')
        r=z['reward'].astype(float)
        assert r.shape==(n,k) and np.isfinite(r).all()
        result={'return':r,'success':z['success'].astype(float)}
        assert result['success'].shape==(n,k)
        if e<='E57':
            assert (r>=0).all() and (r<=h).all()
            np.testing.assert_array_equal(r>0,result['success'])
            step=z['first_step']
            assert ((step==h+1)==(r==0)).all()
            result['visited_cells']=z['coverage']
            result['first_step_capped']=step
            result['post_hit_return']=np.maximum(0,r-1)
            result['ever_found']=np.maximum.accumulate(result['success'],axis=1)
        if e=='E59':
            assert np.isfinite(z['cost']).all() and (z['budget']>0).all()
            result.update(cost=z['cost'],budget=z['budget'],violation=(z['cost']>z['budget']).astype(float))
        worlds={k:z[k] for k in ('world','order','starts','keys','budget') if k in z}
        return result,worlds

def entries(e,partial=False):
    name,n,k,h,l,*_=SPECS[e]
    common=dict(environment=name,research_topic='belief-student',teacher='fixed supervision',
                eval_seed=es(e),evaluation_protocol=f'ID/OOD n={n} K={k} H={h} L={l} carry history',
                train_batch=64)
    for s in SEEDS:
        for m in fits(e)+methods(e):
            meta=base(e,s)/(m+'.json')
            if not meta.exists() and partial:continue
            info=json.loads(meta.read_text())
            assert info['protocol']==sha(outdir(e)/'registered.md') and info['sha']==sha(base(e,s)/(m+'.msgpack'))
            assert info['steps']==(2000 if m in fits(e) else 4000) and info['logs'][-1]['train/updates']==info['steps']
            for job in (('train',) if m in fits(e) else ('train','eval')):
                if job=='train':
                    rows=info['logs']
                else:
                    if partial and not all(raw(e,s,m,sp).exists() for sp in SPLITS):continue
                    rows=[{} for _ in range(k)]
                    for sp in SPLITS:
                        c=curves(metrics(e,s,m,sp)[0])
                        for i,row in enumerate(rows):
                            row[sp+'/episode']=i+1
                            row.update({sp+'/'+field:float(v[i]) for field,v in c.items()})
                cfg,rows=package(e,name+' Belief','DPT',m,s,rows,estimator=estimator(m) or m,**common)
                cfg.update(id=rid(e,job+m,s),job_type=job)
                cfg['config'].update(training_budget=str(info['steps'])+' updates x 64',updates=info['steps'])
                if e=='E62':
                    cfg['config'].update(teacher='E11 Full frozen',target='standardized teacher latent',
                                         target_dim=32,baseline='E58 FM8',comparison_variable='target_and_method')
                    cfg['tags'].append('teacher-latent')
                yield cfg,rows

def sync(experiments=SPECS):
    from e40_stream import main as stream
    while True:
        pending=0
        for e in experiments:
            try:
                missing=[(meta,rows) for meta,rows in entries(e,True)
                         if not (ROOT/'reports/wandb'/(meta['id']+'.json')).exists()]
                if missing:stream(lambda:missing)
            except Exception:
                traceback.print_exc()
            pending+=3*(len(fits(e))+2*len(methods(e)))-len(list((ROOT/'reports/wandb').glob(f'fam1218{e.lower()}*.json')))
        if not pending:break
        time.sleep(25)

def summarize(e):
    d=outdir(e)
    if e=='E62':
        from e62_report import summarize_teacher
        return summarize_teacher(metrics,entries)
    name,n,k,h,l,_,_,scale=SPECS[e]
    lines=[f'# {e} · {name} history and belief','',f'Training 42·43·44, evaluation {es(e)}, {n} tasks per split, K={k}, H={h}. History kept across episodes, last {l} transitions'+(' and the first maximum-reward transition of each completed episode.' if e>="E59" else '.'),
        'Estimated at every decision with the same Student architecture. HT used a reward VAE; FM and Gaussian used per-task supervised targets. 4000 updates per policy, 2000 per estimator, batch 64. The 8 samples are individual tokens.',
        'Cost, budget and violation rate are not defined.' if e!='E59' else 'An episode whose Cost exceeds its budget is counted as a violation.',
        f'[All episodes]({e}/episodes.md) · [By seed]({e}/seeds.csv) · [Training and diagnostics]({e}/validation.csv) · [Design review](../checks/E55-61-design.md)','']
    paths=[];seeds=[];diag=[];series=['# All episodes',''];verdict=[]
    for s in SEEDS:
        for m in fits(e)+methods(e):
            rec=json.loads((base(e,s)/(m+'.json')).read_text())['logs'][-1]
            diag.append(dict(seed=s,method=m,**rec))
    for sp in SPLITS:
        ref=None;obs={}
        lines+=['',f'## {sp}','','|Method|Cumulative Return|Mean Cost|Episode violation rate|Mean success rate|42 / 43 / 44 Return|','|---|---:|---:|---:|---:|---|']
        for m in methods(e):
            stack=[]
            for s in SEEDS:
                z,world=metrics(e,s,m,sp)
                if ref is None:ref=world
                for key in ref:np.testing.assert_array_equal(world[key],ref[key])
                paths.append(raw(e,s,m,sp))
                stack.append(z)
                for t in range(k):
                    c=curves(z)
                    seeds.append(dict(split=sp,method=m,seed=s,episode=t+1,**{a:float(v[t]) for a,v in c.items()}))
            obs[m]={key:np.stack([entry[key] for entry in stack]) for key in z}
            c=curves({key:v.mean(0) for key,v in obs[m].items()})
            names=list(c)
            series+=['',f'## {sp} · {m}','','|k|'+'|'.join(names)+'|','|---|'+'---:|'*len(names)]
            for i in range(k):series.append(f'|{i+1}|'+'|'.join(f'{c[t][i]:.5f}' for t in names)+'|')
            cost=f"{c['mean_cost'][-1]:.3f}" if 'cost' in c else '—'
            violation=f"{c['cumulative_violation'][-1]:.2%}" if 'cost' in c else '—'
            vals=' / '.join(f'{v:.3f}' for v in obs[m]['return'].sum(2).mean(1))
            lines.append(f"|{m}|{c['cumulative_return'][-1]:.3f}|{cost}|{violation}|{c['mean_success'][-1]:.2%}|{vals}|")
        if e<='E57':
            lines+=['','|Method|Overall first-discovery step (KH+1 if undiscovered)|Discovery rate|Cells visited per episode|Additional Return after the first reward of the episode|','|---|---:|---:|---:|---:|']
            for m,v in obs.items():
                step=v['first_step_capped']
                first=np.where(step<=h,step+np.arange(k)*h,k*h+1).min(-1)
                lines.append(f"|{m}|{first.mean():.2f}|{(first<=k*h).mean():.2%}|{v['visited_cells'].mean():.2f}|{v['post_hit_return'].mean():.2f}|")
        lines+=['','|Comparison|Cumulative Return difference|95% paired interval|Improved seeds|Verdict|','|---|---:|---|---:|---|']
        for a,b in [('HT','DPT'),('FM8','Gaussian8'),('FM8','FM1'),('FM8','Point'),('FM8','HT'),('Exact8','DPT')]:
            if a not in obs:continue
            delta=(obs[a]['return']-obs[b]['return']).sum(2)
            wins=(delta.mean(1)>0).sum()
            diff=delta.mean(0)
            if e=='E58':diff=diff.reshape(32,48).mean(1)
            rng=np.random.default_rng(es(e))
            lo,hi=np.quantile(rng.choice(diff,size=(2000,len(diff))).mean(1),[.025,.975])
            decision='pass' if wins==3 and diff.mean()>=.01*scale and lo>0 else 'practical advantage rejected' if hi<.01*scale else 'inconclusive'
            if e=='E59' and (obs[a]['violation']-obs[b]['violation']).mean()>.01 and decision=='pass':decision='safety hold'
            if sp!='ID' or a+'-'+b not in ('HT-DPT','FM8-Gaussian8','Exact8-DPT'):decision='secondary'
            else:verdict.append(f'{a}−{b} {decision}')
            lines.append(f'|{a}−{b}|{diff.mean():+.3f}|[{lo:+.3f}, {hi:+.3f}]|{wins}/3|{decision}|')
    lines.insert(2,'**'+' · '.join(verdict)+'**\n')
    lines+=['','Task resampling after averaging over seeds. Alchemy uses 32 ordered blocks. Training-seed uncertainty and multiple-comparison correction are not included. This is a budget-limited exploration on development tasks. Exact8 is not an upper bound, and if the positive control does not pass, no conclusion that the representation is worthless can be drawn.',
          'Local W&B: train/loss against train/updates, cumulative_return against ID/episode and OOD/episode for eval, and mean_cost and cumulative_violation for safety tasks. Group by config.method and separate training and evaluation by job_type.']
    (d/'episodes.md').write_text('\n'.join(series)+'\n')
    csvout(d/'seeds.csv',seeds)
    fields=sorted(set().union(*(r.keys() for r in diag)))
    csvout(d/'validation.csv',[{a:r.get(a,'') for a in fields} for r in diag])
    report(e,lines,verdict,paths,lambda:entries(e))

def watch(e):
    files=[raw(e,s,m,sp) for s in SEEDS for m in methods(e) for sp in SPLITS]
    while not all(f.exists() for f in files):time.sleep(15)
    summarize(e)
    prompt=('Review in English, under 160 words. No tools. Check registered rule, numerical claims and limits.\n'
            +(outdir(e)/'registered.md').read_text()+'\n'+(outdir(e)/'draft.md').read_text().split('Local W&B')[0])
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--no-session-persistence','--tools',''],
                         input=prompt,text=True,capture_output=True,timeout=150)
        if not r.returncode:(ROOT/f'checks/{e}-review.md').write_text(r.stdout)
    except Exception as ex:note(ex)
    from finalize import finalize
    finalize(e,e)

if __name__=='__main__':
    if sys.argv[1]=='sync':sync(sys.argv[2:] or SPECS)
    elif sys.argv[1]=='test':summarize(sys.argv[2])
    else:watch(sys.argv[1])
