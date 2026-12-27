"""Generate independently checked completion documents and reuse the project's one-shot ledger."""
import fcntl, sys, os
from datetime import datetime
from zoneinfo import ZoneInfo
from config_next import ROOT, D, read, sha, store, EVAL, SEEDS
from local_runs import jobs, LINK, SUITE
from tables import read_rows
import notify_chat as chat

def stamp():
    return datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')

def render(exp):
    if exp=='E20':
        from lineage import validate_replay
        validate_replay()
    folder=ROOT/'reports'/exp
    valid=read(folder/'verified.json')
    for parent,files in [(folder,valid['tables']),(ROOT/'raw',valid['files'])]:
        for f,h in files.items():assert sha(parent/f)==h
    assert read(ROOT/'checks/goal_overlap.json')['overlap']==0
    assert read(folder/'independent.json')['checked']
    curves=read_rows(folder/'curves.csv')
    contrasts=read_rows(folder/'contrasts.csv')
    checks=read_rows(folder/'checks.csv')
    probe=exp=='E19'
    ready=read(ROOT/'ready.json')
    when=ready.get(exp,{}).get('completed') or stamp()
    verdict=' · '.join(k+' '+v for k,v in valid['verdict'].items())
    name='Linear recovery of goals not yet found' if probe else 'Estimator selection by discovery status'
    review=ROOT/'checks'/f'{exp}-review.md'
    review_status=f'[Fable high review](../checks/{exp}-review.md)' if review.exists() and review.stat().st_size else 'awaiting independent review of results'
    n=len(valid['files'])
    doc=[f'# {exp} · DarkPoint · {name}', '',f'**Verification complete {when}** · **{verdict}** · {n}/{n} files','',
      f'[Initial criteria](../../../../research/protocols/20261218_latent_next.md) · [Run registration](../../../../research/protocols/20261218_latent_run.md) · [Pre-review](../checks/design-review.md) · {review_status}','',
      f'Training seeds 42–{max(SEEDS[exp])}, evaluation {EVAL[exp]}, {256 if probe else 512} tasks each for ID and OOD. K=20, H=75. History is kept within a task even when the episode changes. The original budget is restored every episode and the fraction of episodes with C>B is shown in %. 0 new policy training runs.','',
      f'[All episodes per seed]({exp}/curves.csv) · [Contrasts and 95% intervals]({exp}/contrasts.csv) · [Checks]({exp}/checks.csv) · [Raw data](../raw/) · [Verification]({exp}/independent.json)','']
    if (folder/'summary.png').exists():
        doc.extend([f'![{exp} main contrasts]({exp}/summary.png)',''])
    def table(headers,rows):
        doc.extend(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|'])
        for row in rows:doc.append('|'+'|'.join(str(x) for x in row)+'|')
        doc.append('')
    def fmt(v):
        try:return f'{float(v):.4f}'
        except (ValueError,TypeError):return str(v)
    methods=list(dict.fromkeys(r['method'] for r in curves))
    if probe:
        doc.extend(['## E19 · Information read from the same rollouts','',
        'For each of Goal and Raw, only the original form of the existing E04 Student was rolled out. The reward, cost and length of the 256 E10 ID tasks were reproduced per seed. A linear regression fixed on this data was applied to new tasks. The main analysis is the rows among k=2–5 not yet found up to the previous episode, with equal total weight per task. h is the Student history, z the estimated code and e the public evidence. h_true is the correct-code positive control, and h_donor is a control refit with the code of a different task. The policy rollout metrics below are shared by the six probes of each Student.','',
        'The improvement rate is 100 × (1 − method MSE / control MSE). The more positive, the smaller the error. The interval from 5,000 task resamples is conditional on the fitted regression and the donor assignment. Where h is worse than the constant, beware of distribution shift and overfitting. The not-found group changes by episode. Rejection of a linear gain cannot decide nonlinear information or action value.','',
        '[Task counts and MSE by success experience](E19/subgroups.csv)',''])
        for tag in ['goal','raw']:
            row=next(r for r in contrasts if r['student']==tag and r['arm']=='h' and r['base']=='constant' and r['split']=='OOD')
            if float(row['delta'])<0:
                doc.extend([f"**{tag} caution** · On OOD the MSE of h was {abs(float(row['delta'])):.2f}% higher than the development-mean constant prediction. Improvement over h is interpreted together with this baseline.",''])
        if 'warnings' in valid:
            nbad=valid['warnings']['history_worse_than_dev_average']
            doc.extend([f'In {nbad} of all 12 seed·split·Student combinations, the main-analysis error of h was larger than the development mean. The table that applies the regression trained only on not-found rows of k=2–5 unchanged after discovery is an extrapolation. It is not used as a direct measure of subsequent information.', '',
                        '### Post-hoc check · MSE of z itself against the correct answer, without regression','',
                        '[Aggregation scope](../../../../research/protocols/20261218_E19_readback.md) · [Full per-seed](E19/direct_z_readback.csv). This is the per-coordinate MSE of a standardized single code. 0 is the training code mean. It is distinct from a calibration score of a probability distribution. The discovery targets and history composition differ by episode, so no causal effect is estimated.',''])
            direct=read_rows(folder/'direct_z_readback.csv')
            def grouped():
                for sp in ('ID','OOD'):
                    for tag in ('goal','raw'):
                        for subset in ('pre2to5','pre6to20','post6to20'):
                            group=[r for r in direct if (r['split'],r['student'],r['subset'])==(sp,tag,subset)]
                            assert len(group)==3
                            yield [sp,tag,subset,*[fmt(sum(float(r[f]) for r in group)/3) for f in ('mse','donor_mse','zero_mse')]]
            table(['Split','Student','Phase','Estimated','Exchanged','0'],grouped())
            doc+=['### Registered main analysis · linear regression of goal coordinates','']
        def probe_rows():
            for sp in ['ID','OOD']:
                for m in methods:
                    subset=[r for r in checks if r['split']==sp and r['student']+'_'+r['probe']==m]
                    avg=lambda f:sum(float(r[f]) for r in subset)/len(subset)
                    yield [sp,m,*[fmt(avg(k)) for k in ['goal_mse','constant_mse','code_mse','direction_mse']],
                           '/'.join(r['test_tasks'] for r in subset)]
        table(['Split','Input','Goal MSE','Constant MSE','Correct-code MSE','Direction MSE','Valid task count'],probe_rows())
    else:
        doc.extend(['## E20 · Rollouts and derived contrasts','',
        'With the frozen Goal Teacher, episodes 1–5 are all Gaussian. After that GG keeps Gaussian and GF is FM Euler 16. Gate uses G for all later episodes if there was at least one success by episode 5, and F if not found. Reverse is the opposite-assignment check. RandomRate is the expectation of a random assignment matched in F fraction per seed and split. Gate and Reverse were computed with the whole actual late path after confirming the identical early phase. SpreadG was rolled out directly with a G whose sample variance is matched to F when not found.','',
        'The main contrast is the OOD cumulative Return of Gate − RandomRate. The interval from 5,000 seed·task cross-resamples is used for the main verdict. Results resampling tasks only are also kept in the CSV. The mean Cost and episode violation rate criteria are judged independently from point estimates over all 20 episodes. The variance contrast is tested only after the main contrast is supported. The causality of the discovery signal, the multimodality of FM, or Student performance are not established by this result.',''])
        doc+=['[Discovery, revisits and runtime](E20/discovery.csv). ratio_median is the post-decode variance-sum ratio of a separate sample not used for the adjustment. clip_pct is the fraction that hit the scale limit.','']
        table(list(checks[0].keys()),([fmt(v) for v in r.values()] for r in checks))
        doc.extend(['**Interpretation of the verdict** · On OOD, the median variance-sum ratio of the adjusted G to F was 0.89793 and did not pass the pre-set lower bound of 0.90. The conditional selection effect and the effect of FM itself are distinguished. Because episodes end early on success, a decrease in Cost per episode does not guarantee a decrease in hazard exposure per unit time.', '',
                    'Right after the review, the E20 replay receipt and the hashes of the original evaluator, registration text and E18 were compared again, and checking them was made mandatory at analysis and publication. The simulator and evaluation code were kept unchanged.', ''])
        extra=read_rows(folder/'discovery.csv')
        def findings():
            for sp in ('ID','OOD'):
                for m in methods:
                    items=[r for r in extra if r['split']==sp and r['method']==m]
                    yield [sp,m,*[fmt(sum(float(r[key]) for r in items)/len(items)) for key in
                        ('missed_before','hit5_pct','hit20_pct','discovered_after_miss_pct','repeat_after_hit')]]
        doc+=['### Exploration and revisits','', 'The denominator of the discovery rate is the number of tasks. Late first discovery is counted over tasks not found in the early phase, and late repeat successes over tasks found in the early phase. Per-seed means are combined with equal weight.','']
        table(['Split','Method','Failures before first discovery','Found by episode 5 (%)','Found by episode 20 (%)','Late first discovery (%)','Late repeat successes'],findings())
    doc+=['## Contrasts','']
    table(['Split','Policy','Method','Contrast','Metric','Difference','95% interval','Per-seed differences'],(
        [r['split'],r.get('student','Goal'),r['arm'],r['base'],r['metric'],fmt(r['delta']),
        fmt(r['low'])+' ~ '+fmt(r['high']),' / '.join(fmt(r['s'+str(s)]) for s in SEEDS[exp])] for r in contrasts))
    def capture(r):
        return [r['method'].split('_')[0] if probe else r['method'],r['k'],*[fmt(r[f])+('%' if 'violation' in f else '') for f in ('reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')]]
    headers=['Method','k','Return','Cost','Violation rate','Cumulative Return','Cumulative Cost','Mean Cost','Cumulative episode violation rate']
    for sp in ('ID','OOD'):
        data=[r for r in curves if r['seed']=='mean' and r['split']==sp and (not probe or r['method'] in ('goal_h','raw_h'))]
        doc.extend([f'## {sp} · 20 episodes',''])
        table(headers,[capture(r) for r in data if r['k']=='20'])
        doc.extend([f'### {sp} · all episodes',''])
        table(headers,[capture(r) for r in data])
    links={m:[] for m in methods}
    uploaded=0
    for meta,rows in jobs(exp):
        rec=ROOT/'reports/wandb'/(meta['id']+'.json')
        c=meta['config']
        if rec.exists():
            assert read(rec)['sha']==c['data_sha256'] and read(rec)['length']==20
            links[c['method']].append(f"[s{c['seed']}]({LINK}/runs/{meta['id']})")
            uploaded+=1
        else: links[c['method']].append(f"s{c['seed']} waiting")
    doc+=['## Local W&B','',f'[Project]({LINK}) · {uploaded}/{len(methods)*len(SEEDS[exp])} confirmed. config.comparison_suite = {SUITE}, config.experiment_id = {exp}, job_type = {"diagnostic" if probe else "eval"}. Group by config.method and show cumulative_return, mean_cost and cumulative_violation for each of ID/episode and OOD/episode.']
    if probe: doc+=['prehit_k2_5_goal_mse is the main metric summarized in the last row. The goal_mse curve is over all tasks of each episode.']
    doc.append('')
    table(['Method','Confirmed runs'],[(m,' · '.join(links[m])) for m in methods])
    path=ROOT/'reports'/f'{exp}.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(doc)+'\n')
    tmp.replace(path)
    ready[exp]=dict(file=f'reports/{exp}.md',completed=when,verified=n,target=n)
    store(ROOT/'ready.json',ready)
    index=['# DarkPoint · E19 and E20','','[Run registration](../../../research/protocols/20261218_latent_run.md) · [Status](status.json)','']
    for k in SEEDS:
        index.append(f"- [{k}](reports/{k}.md) · "+ready[k]['completed'] if k in ready else f'- {k} · awaiting verification')
    (ROOT/'REPORTS.md').write_text('\n'.join(index)+'\n')
    print(exp,verdict,uploaded)

if __name__=='__main__':
    os.umask(0o077)
    with (ROOT/'report.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        render(sys.argv[1])
