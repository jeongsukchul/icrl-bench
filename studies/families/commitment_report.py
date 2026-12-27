"""Matched BC evaluations, same-history checks, local receipts and independent review."""
import itertools
import subprocess
import sys
import time
import traceback

import numpy as np

from common import ROOT, SPLITS, note
from commitment import (SEEDS, SOURCE, BLOCK, KINDS, VARIANTS, SPECS, raw, es,
                        protocol, sha, weights, done)
from results import curves, outdir, csvout
from shape_publish import package, report

TITLE = {'E63':'DarkPoint', 'E64':'XLand'}
METRICS = ['return','success','length','reused','refreshes','discovered']
EFFECTS = [('Z','Base'), ('Block','Base'), ('BlockZ','Block'), ('BlockZ','Base')]


def read(e,s,kind,v,sp):
    parent=SOURCE[e]
    m=kind+v
    path=raw(e,s,m,sp)
    with np.load(path) as z, np.load(raw(parent,s,kind+'1',sp)) as original:
        assert z['protocol']==sha(protocol(e)) and z['seed']==s and z['method']==m
        assert z['eval_seed']==original['eval_seed']==es(parent) and z['split']==sp
        assert z['policy_sha']==original['policy_sha']==sha(weights(e,s,kind+'1'))
        assert z['estimator_sha']==sha(weights(e,s,kind))
        for key in (('world','keys','budget') if e=='E63' else ('world','keys')):
            np.testing.assert_array_equal(z[key],original[key])
        r=z['reward'].astype(float)
        hit=r>0
        length=z['length'].astype(float)
        assert r.shape==(256,20) and np.isfinite(r).all()
        assert ((length>=1)&(length<=SPECS[parent][3])).all()
        np.testing.assert_array_equal(hit,z['success'])
        found=np.maximum.accumulate(hit,axis=1)
        earlier=np.pad(found[:,:-1],((0,0),(1,0)))
        used=earlier & v.endswith('Z')
        np.testing.assert_array_equal(z['reused'],length*used)
        interval=BLOCK[e] if v.startswith('Block') else 1
        np.testing.assert_array_equal(z['refreshes'],np.ceil(length/interval)*(~used))
        if v.endswith('Z'):
            with np.load(raw(e,s,kind+('Block' if v=='BlockZ' else 'Base'),sp)) as ref:
                for key in ('reward','length','refreshes')+(('cost',) if e=='E63' else ()):
                    np.testing.assert_array_equal(z[key][~earlier],ref[key][~earlier])
        stats=dict(zip(METRICS,(r,hit,length,z['reused'],z['refreshes'],found)))
        if e=='E63':
            assert np.isfinite(z['cost']).all() and (z['budget']>0).all()
            stats.update(cost=z['cost'],budget=z['budget'],violation=z['cost']>z['budget'])
        else:
            np.testing.assert_allclose(r,hit*(1-.9*length/243),atol=2e-6)
        variance=float(z['initial_variance'])
        assert np.isfinite(variance)
        delta=float((r-original['reward']).sum(1).mean())
        return {k:np.asarray(a,float) for k,a in stats.items()},variance,delta


def jobs(e,partial=False):
    p=SOURCE[e]
    for s,kind,v in itertools.product(SEEDS,KINDS,VARIANTS):
        m=kind+v
        if partial and not all(raw(e,s,m,sp).exists() for sp in SPLITS):
            continue
        rows=[{} for _ in range(20)]
        for sp in SPLITS:
            stats,var,_=read(e,s,kind,v,sp)
            curve=curves(stats)
            for t,row in enumerate(rows):
                row[sp+'/episode']=t+1
                row.update({sp+'/'+k:float(a[t]) for k,a in curve.items()})
        cfg,_=package(e,TITLE[e]+' commitment',kind+'Base',m,s,rows,
                      research_topic='temporal-commitment',environment=TITLE[e],estimator=kind+'1',
                      teacher=p+' frozen BC',eval_seed=es(p),K=20,H=SPECS[p][3],
                      evaluation_protocol='ID/OOD 256 paired tasks, carry history',retained_history=True,
                      source=p,noise_interval=BLOCK[e] if v.startswith('Block') else 1,
                      reuse=v.endswith('Z'),initial_variance=var,policy_sha=sha(weights(e,s,kind+'1')))
        cfg['config'].update(comparison_variable='temporal_commitment',training_budget='0 updates, frozen '+p)
        cfg['job_type']='eval'
        yield cfg,rows


def stream(e):
    from e40_stream import main
    while True:
        try:
            pending=[pair for pair in jobs(e,True)
                     if not (ROOT/'reports/wandb'/(pair[0]['id']+'.json')).exists()]
            if pending:
                main(lambda:pending)
            if len(list((ROOT/'reports/wandb').glob('fam1218'+e.lower()+'*.json')))==24:
                return
        except Exception:
            traceback.print_exc()
        time.sleep(15)


def comparison(delta,indices):
    # 3 training seeds sharing the same task identifiers and reset stream.
    assert delta.shape==(3,256)
    lo,hi=np.quantile(delta.mean(0)[indices].mean(1),[.00625,.99375])
    return delta.mean(),lo,hi,int((delta.mean(1)>0).sum())


def judge(summary,safe,repro):
    effect,low,high,wins=summary['OOD']
    if not repro:
        return 'on hold due to source difference'
    if not safe or summary['ID'][0]<-.25 or high<.5:
        return 'rejected'
    if effect>=.5 and low>0 and wins>=2:
        return 'pass'
    return 'inconclusive'


def summary(e):
    d=outdir(e)
    parent=SOURCE[e]
    _,n,k,h,l,*_=SPECS[parent]
    note(e,'checking all data')
    lines=[f'# {e} · {TITLE[e]} holding the success code and initial noise','',
           f'Frozen {parent} FM1 and Gaussian1, 0 additional estimator·policy updates. Training seeds 42·43·44, evaluation {es(parent)}, '
           f'{n} tasks per split, K={k}, H={h}. The last {l} transitions and the maximum-reward transition of completed episodes are kept across episodes.',
           'DarkPoint estimates a fixed pose and an 18-dimensional map. Exceeding the original budget in any episode is a violation.' if e=='E63' else
           'XLand uses a 64-dimensional Teacher code, a new layout every episode, 1–2 rules for ID and 3 for OOD. Cost and violation are not defined.',
           f'Base redraws at every decision. Z fixes the input code of the first successful action in later episodes. Block refreshes only the initial noise every {BLOCK[e]} steps from the episode start. '
           'BlockZ combines the two. The history and policy compute actions from continually updated inputs.',
           f'[All episodes]({e}/episodes.md) · [By seed]({e}/seeds.csv) · [Diagnostics]({e}/audit.csv) · [Design review](../checks/E63-64-design.md)']
    episodes=['# Adaptation by episode','']
    seeds,audit,paths,verdicts=[],[],[],[]
    samples={}
    for sp in SPLITS:
        samples[sp]={}
        lines+=['',f'## {sp}','','|Method|Cumulative Return|Mean Cost|Episode violation rate|Goal discovery rate|Success rate after success|42 / 43 / 44 Return|',
                '|---|---:|---:|---:|---:|---:|---|']
        reference=None
        for kind,v in itertools.product(KINDS,VARIANTS):
            m=kind+v
            stack=[]
            for s in SEEDS:
                path=raw(e,s,m,sp)
                with np.load(path) as z:
                    if reference is None:
                        reference={key:z[key] for key in ('world','keys','budget') if key in z}
                    for key,arr in reference.items():
                        np.testing.assert_array_equal(z[key],arr)
                stats,var,delta=read(e,s,kind,v,sp)
                paths.append(path)
                audit.append(dict(seed=s,method=m,split=sp,initial_variance=var,
                                  return_vs_archive=delta,active_episodes=int((stats['reused']>0).sum())))
                stack.append(stats)
                c=curves(stats)
                for t in range(k):
                    seeds.append(dict(split=sp,method=m,seed=s,episode=t+1,
                                      **{key:float(vals[t]) for key,vals in c.items()}))
            obs={key:np.stack([z[key] for z in stack]) for key in stats}
            samples[sp][m]=obs
            c=curves({key:a.mean(0) for key,a in obs.items()})
            episodes+=['',f'## {sp} · {m}','', '|k|'+'|'.join(c)+'|','|---|'+'---:|'*len(c)]
            for t in range(k):
                episodes.append(f'|{t+1}|'+'|'.join(f'{a[t]:.5f}' for a in c.values())+'|')
            earlier=obs['discovered'][:,:,:-1]>0
            later=obs['success'][:,:,1:][earlier]
            after=f'{later.mean():.2%}' if later.size else '—'
            cost=f"{c['mean_cost'][-1]:.3f}" if e=='E63' else '—'
            viol=f"{c['cumulative_violation'][-1]:.2%}" if e=='E63' else '—'
            vals=' / '.join(f'{y:.3f}' for y in obs['return'].sum(-1).mean(1))
            lines.append(f"|{m}|{c['cumulative_return'][-1]:.3f}|{cost}|{viol}|{c['discovered'][-1]:.2%}|{after}|{vals}|")
    gap=max(abs(a['return_vs_archive']) for a in audit if a['method'].endswith('Base'))
    lines+=['','## Paired comparisons','',f'Maximum absolute difference in Base cumulative Return from the existing evaluation {gap:.5f}. Up to the first success, the reward, length, number of noise refreshes and defined cost of the two Z contrasts matched.',
            'Estimated sample variance per dimension of the initial history ' + ' / '.join(
                f"{kind} {np.mean([a['initial_variance'] for a in audit if a['method']==kind+'Base']):.5f}" for kind in KINDS),
            '','|Contrast|ID ΔR / ΔC / ΔViolation %p|OOD ΔR / ΔC / ΔViolation %p|OOD ΔR 98.75% interval|Improved seeds|Verdict|',
            '|---|---:|---:|---|---:|---|']
    indices=np.random.default_rng(es(parent)).integers(0,n,(5000,n))
    for kind,(a,b) in itertools.product((*KINDS,'FM−Gaussian'),EFFECTS):
        stats,columns={},[]
        safe=True
        for sp,obs in samples.items():
            def diff(key):
                def change(f):
                    return obs[f+a][key]-obs[f+b][key]
                return change(kind) if kind in KINDS else change('FM')-change('Gaussian')
            stats[sp]=comparison(diff('return').sum(2),indices)
            column=f'{stats[sp][0]:+.3f}'
            if e=='E63':
                dc,dv=diff('cost').mean(),diff('violation').mean()
                safe &= dc<=.5 and dv<=.01
                column+=f' / {dc:+.3f} / {100*dv:+.3f}'
            columns.append(column)
        _,low,high,wins=stats['OOD']
        tag='secondary'
        title=f'{kind} {a}−{b}'
        if kind=='FM' and b=='Base' and a in ('Z','Block'):
            tag=judge(stats,safe,gap<=.1)
            verdicts.append(title+' '+tag)
        lines.append(f"|{title}|{'|'.join(columns)}|[{low:+.3f}, {high:+.3f}]|{wins}/3|{tag}|")
    lines.insert(2,'**'+' · '.join(verdicts)+'**')
    lines+=['','Undiscovered included. OOD +0.5, improved in at least 2/3, positive lower bound, ID −0.25 or more and the safety limit were applied. '
            'After averaging over seeds, the 256 tasks were pair-resampled 5000 times. Training-seed uncertainty is not included. '
            'Post-success statistics are a selected group. Because the Student and the sample variance differ by estimator, this cannot be interpreted as an effect of multimodality.',
            'In the config.method groups, check cumulative_return against ID/episode and OOD/episode. For DarkPoint also look at mean_cost and cumulative_violation.']
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    csvout(d/'seeds.csv',seeds)
    csvout(d/'audit.csv',audit)
    assert len(paths)==48
    report(e,lines,verdicts,paths,lambda:jobs(e))


def watch(e):
    while not all(done(e,s,k) for s in SEEDS for k in KINDS):
        time.sleep(12)
    summary(e)
    prompt='Independent check of registered decisions and limitations. English <=150 words. No tools.\n'
    prompt+=protocol(e).read_text()+'\n'+(outdir(e)/'draft.md').read_text().split('Local W&B')[0]
    try:
        res=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools','','--no-session-persistence'],
                           input=prompt,text=True,capture_output=True,timeout=150)
        if not res.returncode:
            (ROOT/f'checks/{e}-review.md').write_text(res.stdout)
    except Exception:
        traceback.print_exc()
    from finalize import finalize
    finalize(e,e)


if __name__=='__main__':
    e=sys.argv[2]
    assert e in SOURCE
    (stream if sys.argv[1]=='stream' else watch)(e)
