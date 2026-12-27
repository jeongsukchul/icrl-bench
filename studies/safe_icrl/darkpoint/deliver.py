"""Local completion reports. Never wait for W&B to make a verified result readable."""
from collections import defaultdict
from datetime import datetime
import json
from statistics import fmean
from zoneinfo import ZoneInfo

from evidence import ROOT, REPORT, SPLITS, write, sha
from catalog import PROJECT_URL, TOPIC, ES, all_runs, read, describe

TARGETS = {'E01':80,'E02':24,'E03':6,'E04':18,'E05':20,'E06':25,'E07':20,'E08':10}
PROTOCOL = dict(E01='interventions',E02='interventions',E03='interventions',E04='student_eval',
                E05='estimators',E06='noise',E07='matched_history',E08='matched_history')
CAUTION = {
    'E01':'The main comparison is the estimated code versus an independent valid code of the first-episode Goal Teacher. Replay and same-history projection are verification conditions.',
    'E02':'The verdict is whether to expand, based on the OOD difference between matched and shuffle on estimated input. Seed 42 is a pilot.',
    'E03':'SCARED 30M and history-only 27,000,600 have different budgets. Use them only as reference lines.',
    'E04':'The main comparison is 8-step-refresh Student Goal − Student Raw. Episode is an auxiliary condition. The reference policy is not mixed into the main comparison.',
    'E05':'The main comparison is GMM4 − GMM1. The FM control and the ID tolerance condition are checked separately. 813 updates, one sample per episode.',
    'E06':'Only the first episode of the 20-episode tasks was repeated 4 times. ID independent noise and independent valid goal are the main comparison.',
    'E07':'This is a post-hoc diagnostic. It compares the late energy score of FM − Gaussian. The E05 rollouts were reused.',
    'E08':'This is a post-hoc diagnostic. If the late energy of GMM1 − GMM4 is negative, GMM4 is worse. The cause is not yet determined.',
}
FILTER = {'E02':'DP-E02-estimated-1901','E04':'DP-E04-sample8-1801','E05':'DP-FrozenGoal-1217'}


def verdict(e,state):
    if e in ('E07','E08'):
        return ' · '.join(sp+' '+state['matched'][sp][e] for sp in SPLITS)
    return ' · '.join(k.removeprefix(e+'_')+' '+str(v) for k,v in state['rules'].items()
                      if k.startswith(e) and 'guard' not in k)


def curve(meta,rows):
    cfg=meta['config']
    return cfg['method'],cfg['seed'],rows


def episode_table(series,split,summary):
    lines=['|Method|k|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method,values in sorted(series.items()):
        for k,group in enumerate(zip(*values),1):
            if summary and k!=len(values[0]):continue
            def mean(key):return fmean(row[split+'/'+key] for row in group)
            cells=[f'{mean(key):.3f}'+('%' if 'violation' in key else '')
                   for key in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')]
            lines.append('|'+method+'|'+str(k)+'|'+'|'.join(cells)+'|')
    return lines


def paired(e):
    rows=[]
    for r in read('contrasts.csv'):
        a=describe(r['a'],42)
        if a['config']['experiment_id']!=e:continue
        b=describe(r['b'],42)
        label=a['config']['method']+' − '+b['config']['method']
        cells=[f"{float(r[x+'_mean']):+.3f} [{float(r[x+'_low']):+.3f}, {float(r[x+'_high']):+.3f}]" for x in 'RCV']
        rows.append(f"|{label}|{r['split']}|{r['k']}|"+'|'.join(cells)+'|')
    if not rows:return []
    return ['## Paired differences','','Training seeds were first averaged per task and then the 256 tasks were resampled. Brackets are 95% intervals with the models fixed.','',
            '|Contrast|Split|k|Δ cumulative Return|Δ mean Cost|Δ violation rate %p|','|---|---|---:|---:|---:|---:|',*rows,'']


def links(e,entries):
    group=defaultdict(list)
    for meta,rows in entries:
        cfg=meta['config']
        key=(meta['job_type'],cfg['method'],cfg['comparison_suite'])
        uid=meta['id']
        done=(REPORT/'wandb'/(uid+'.json')).exists()
        text=f"s{cfg['seed']}"
        group[key].append((cfg['seed'],f'[{text}]({PROJECT_URL}/runs/{uid})' if done else text+' waiting'))
    if e=='E04':
        for arm in ('goal','raw'):
            for seed in range(42,45):
                uid=f'dp1217e04train{arm}{seed}'
                key=('train','Student '+arm.title(),'DP-E04-training-1001')
                ready=(ROOT/'bw/training'/f'{arm}_s{seed}'/'metrics.jsonl').exists()
                group[key].append((seed,f'[s{seed}]({PROJECT_URL}/runs/{uid})' if ready else f's{seed} waiting'))
    job='diagnostic' if e in ('E07','E08') else 'eval'
    suite=FILTER.get(e,f'DP-{e}-{ES[e]}')
    lines=['## View in W&B','',
           f'[Project]({PROJECT_URL}) · [Logging and filter guide](../../../../../research/WANDB.md)',
           '',f'- In Filter, select config.experiment_id = {e}, Job Type = {job}, config.comparison_suite = {suite}.',
           '- Set Group by to config.method. '+'To see only seed 44, narrow with config.seed = 44 and ungroup.',
           '- The X axis is ID/episode or OOD/episode. '+
           ('Compare energy, corrected_mean_mse, variance and action_mse of the same split.' if job=='diagnostic'
            else 'Look at cumulative_return, mean_cost and cumulative_violation of the same split together.'),
           '- Training is separated as Job Type = train. Training amount and final evaluation episode are separate axes.','']
    if e=='E05':
        lines+=['To see only FM and Gaussian, add compare-fm-gaussian to Tags. GMM4 and GMM1 are compare-gmm4-gmm1.','']
    if e=='E04':
        lines+=['During training, use DP-E04-training-1001 and Job Type = train. The 32-task intermediate validation and the final 256 tasks are separated.','']
    lines+=['|Job|Method|Comparison suite|Open Run directly|','|---|---|---|---|']
    for (job,method,suite),items in sorted(group.items()):
        lines.append('|'+job+'|'+method+'|'+suite+'|'+' · '.join(v for _,v in sorted(items))+'|')
    return lines


def render(state):
    (REPORT/'reports').mkdir(exist_ok=True)
    groups=defaultdict(list)
    for run,rows in all_runs():
        groups[run['config']['experiment_id']].append((run,rows))
    ready=REPORT/'ready.json'
    prior=json.loads(ready.read_text()) if ready.exists() else {}
    now=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    index=['# DarkPoint reports by hypothesis','',f'Last checked {now} · [W&B usage](../../../../research/WANDB.md) · [Research judgment](../../../../research/SYNTHESIS.md) · [Training status](../reports/status.md) · [Review queue](queue.md)','',
           'A report opens once all required methods and seeds of the final evaluation are verified. It does not wait for W&B records. The verdict is the output of the registered rule, and paper claims are decided after independent review.','',
           '|Report|Progress by hypothesis|Completion time|W&B verification|','|---|---|---|---|']
    records={}
    for e,(topic,_,_,question) in TOPIC.items():
        entries=groups[e]
        tests=[(m,r) for m,r in entries if m['job_type']!='train']
        count=len(tests)
        by_method=defaultdict(list)
        for m,r in tests:
            name,seed,_=curve(m,r)
            by_method[name].append(seed)
        seeds=list(range(42,45 if e in ('E02','E03','E04') else 47))
        done=count==TARGETS[e] and all(sorted(x)==seeds for x in by_method.values())
        if e=='E04':
            done=done and len(state.get('student_files',[]))==12
        when=prior.get(e,{}).get('completed') or now if done else None
        records[e]=dict(completed=when,verified=count,target=TARGETS[e],file=f'reports/{e}.md')
        uploaded=sum((REPORT/'wandb'/(m['id']+'.json')).exists() for m,_ in entries)
        index.append(f"|[{e} · {topic}](reports/{e}.md)|{count}/{TARGETS[e]} methods·seeds|{when or 'waiting'}|{uploaded}/{len(entries)}|")
        page=[f'# {e} · {topic}','',question,'',CAUTION[e],'',
              f"[Report list](../REPORTS.md) · [Pre-registered conditions](../../../../../research/protocols/20261217_{PROTOCOL[e]}.md) · [Per-seed curves](../episodes.csv) · [W&B](#view-in-wb)",'',
              f"Evaluation seed {ES[e]}, training {seeds[0]}–{seeds[-1]}, 256 tasks each for ID and OOD. H=75, K=20. "+
              ('Limited to the first episode.' if e=='E06' else 'History is kept across episodes and the budget is restored every episode.'),'']
        if done:
            page += [f'**Verification complete {when}**','',verdict(e,state),'']
            if e=='E05':
                page+=['Only FM versus GMM4 meets the ID criterion. Even though the OOD Return of FM versus Gaussian is high, it did not meet the recommendation criterion of this comparison.','']
            if e in ('E07','E08'):
                page+=['[Four same-history sources and per-seed differences](../matched.md) · [Post-hoc decomposition](../decomposition.md) · [Actual rollouts of E05](E05.md)',
                       '', 'Inference was recomputed and no additional actions were executed. All rollout numbers belong only to the corresponding source of the original E05.','']
                for sp in SPLITS:
                    page+=[f'## {sp} episodes 16–20','','|Estimator|Energy|Mean MSE|Sample MSE|Variance|Action MSE|','|---|---:|---:|---:|---:|---:|']
                    for name in sorted(by_method):
                        pool=[v for m,r in tests if m['config']['method']==name for v in r[15:]]
                        cells=[f"{fmean(v[sp+'/'+field] for v in pool):.4f}" for field in ('energy','corrected_mean_mse','sample_mse','variance','action_mse')]
                        page.append('|'+name+'|'+'|'.join(cells)+'|')
                    page+=['']
            else:
                actual=defaultdict(list)
                for m,r in tests:actual[m['config']['method']].append(r)
                page+=['A per-episode violation is C>B, and the cumulative violation rate is the fraction of violations among episodes completed so far. Seeds are weighted equally.','']
                for sp in SPLITS:
                    page += [f'## {sp} last episode and cumulative values','',*episode_table(actual,sp,True),'']
                page+=paired(e)
        else:
            page += [f'**Awaiting verification {count}/{TARGETS[e]}** · Baseline policies are also included in the count. No verdict is made from a subset of seeds.','']
        page+=links(e,entries)
        if done and e not in ('E07','E08'):
            for sp in SPLITS:
                page+=['',f'## {sp} all episodes and cumulative values','',*episode_table(actual,sp,False)]
        write(records[e]['file'],'\n'.join(page))
    index+=['','Times are when this system first verified the result. The W&B column is the stored fixed-length records; the live training stream is linked separately within E04.']
    write('REPORTS.md','\n'.join(index))
    write('ready.json',json.dumps(records,indent=2,ensure_ascii=False))
