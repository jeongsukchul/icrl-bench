"""Verified local report and existing per-chat delivery ledger."""
import csv,sys,fcntl
from datetime import datetime
from zoneinfo import ZoneInfo
from paths import ROOT, D, I, SEEDS,ES,sha,read
from record import CFG,jobs
import notify_chat as chat

def stamp():
    return datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')

def fmt(v):
    if v=='NA':return '—'
    try:return f'{float(v):.5f}'
    except ValueError:return v

def render(e):
    env,k,h,n,var,base=CFG[e]
    folder=ROOT/'reports'/e
    source=read(folder/'verified.json')
    assert all(sha(ROOT/'raw'/f)==value for f,value in source['files'].items())
    def rows(filename):
        with (folder/filename).open(newline='') as file:
            return list(csv.DictReader(file))
    curves,contrasts,checks=map(rows,('curves.csv','contrasts.csv','checks.csv'))
    ready=chat.load(ROOT/'ready.json')
    when=ready.get(e,{}).get('completed') or stamp()
    verdict=' · '.join(k+' '+v for k,v in source['verdict'].items())
    link='http://127.0.0.1:8080/sukchul/icrl-bench'
    total=len(SEEDS[e])*2*(2 if e=='E10' else 1)
    lines=[f'# {e} · {env}', '',f'**Verification complete {when}** · registered verdict **{verdict}** · {total}/{total} splits·seeds·models','',
           f'[Registration original](../../../../research/protocols/20261218_latent.md) · [Pre-run addendum](../../../../research/protocols/20261218_latent_addendum.md) · [All seeds·episodes]({e}/curves.csv) · [Paired differences]({e}/contrasts.csv) · [Checks]({e}/checks.csv) · [Raw data](../raw/)',
           '',f'Training seeds {list(SEEDS[e])}, evaluation {ES[e]}, {n} tasks each for ID·OOD per seed, K={k}, H={h}. History kept between episodes. 0 additional training runs.','']
    if e=='E09':
        lines+=['This is a post-hoc analysis that reuses the saved E07 histories. The 4 sources were weighted equally, and one original noise sample was restored at the first observation of episodes 16~20. The tanh mean action MSE against the correct code of the frozen PPO-Lag Teacher that encodes only the goal was computed. There are no new rollouts, so Return, Cost and violation rate do not apply.',
          '', 'original is the actual residual, rotate is 4 coordinate-pair plane rotations, and sign is a sign perturbation of allowed coordinates. The residual length and boundary coordinates were kept. Of the 8 variants each, only the terms actually changed are compared. donor is limited to the cases where the residual of a different task can be transplanted. For acceptance rates and conditional differences, see the check table. The rejection rate is the fraction of pairs that cannot be rotated or coordinates whose sign cannot be changed. The displacement-corrected column is the action change relative to the original divided by the squared code displacement.',
          '', 'The main contrast is the difference on OOD between the actual FM residual and each of the rotation and sign controls. If positive, the action error in the original direction is larger. There is no guarantee that an arbitrary direction is a code the Teacher can generate, nor does it mean that the error direction can be changed with the correct code at deployment.']
    if e=='E17':
        lines+=['48 rules × 32 repetitions. On OOD the axis presentation order of the same rules was grouped and changed. Cost and violation rate are undefined. Only the color choice of episode 6 is switched from Axis Gaussian to Axis FM, after which Gaussian resumes. The two branches were evaluated with the same random numbers and weighted by the switching probability. Schemes with a trailing 25 take the top 25% of the batch ranking and give boundary ties equal probability.',
          '', 'stay is staying, always is switching all, random is fully random, and disagree is random with priority on differing proposals. reward is the immediate expected reward, info the observation entropy, future the optimal continuation value, qstar the sum of immediate reward and optimal continuation value, and qpi the sum integrated over the action distribution of the Gaussian-resuming policy. All are ranked by the score of the FM proposal minus the Gaussian proposal.',
          '', 'The main metric is the actual cumulative Return of qstar25 minus reward25 and disagree25 respectively. Policy scores used the known transition table and the axis generating distribution. The actual future axes, the correct rule and future action noise were not input. The optimal continuation value is used only for ranking, and the table records the actual results after resuming. The 95% interval cross-resampled rules and repetitions. Repetition-level intervals and overlap rates are in the contrast and check CSVs.']
    if e=='E18':
        lines[4]=f'[Registration original](../../../../research/protocols/20261218_handoff.md) · [All seeds·episodes]({e}/curves.csv) · [Paired differences]({e}/contrasts.csv) · [Checks]({e}/checks.csv) · [Raw data](../raw/)'
        lines+=['GG and FF keep using Gaussian and FM respectively. FG and GF swap with each other after episode 5 ends. The goal-only Teacher policy of E05 was fixed. Both estimators read the full history actually executed and use one code per episode. FM is Euler 16. The budget is restored every episode and the fraction of episodes whose Cost exceeded the budget is shown in %.',
                '', 'The main metric late_return is the cumulative Return over episodes 6–20. P is the effect of changing the early phase from G to F, and T the effect of changing the late phase from G to F. P−T is FG−GF. interaction is FF−FG−GF+GG. final5_return is over episodes 16–20, and total_return, mean_cost and violation_pp over episodes 1–20. The safety criterion compared FG with GG and with GF on both splits.',
                '', 'The exposure lengths of the early and late phases differ, and late actions also change the history. It cannot be interpreted as a pure accuracy difference between estimators or as a causal effect of information. Separately from the task interval, the seed·task cross-resampling results are in cross_low and cross_high of the contrast CSV.',
                '', f"Compared with the previous device, the maximum absolute difference of the first-episode code of E05 ID seed 42 is G {float(checks[0]['replay42_ID_first_max']):.3g}, F {float(checks[1]['replay42_ID_first_max']):.3g}. Tasks whose full 20-episode results and lengths matched are {100*float(checks[0]['replay42_ID_task_match']):.1f}% and {100*float(checks[1]['replay42_ID_task_match']):.1f}% respectively. In this run, the two groups with an identical early phase matched in early results and in both candidates up to the start of episode 6."]
        streams=read(ROOT/'checks/E18-action-streams.json')
        lines+=['', 'Reproduction scope · Even though the first code was close between the earlier A6000 and the current V100, the full closed-loop trajectories did not match. The batch size also changed. It is not compared directly with the absolute scores of E05. The four conditions here changed only the selection at the switching point within the same V100 program.',
                '', f"The budgets and initial keys of the existing seed 42 were regenerated and confirmed. Over {sum(r['rows'] for r in streams.values()):,} ID·OOD actions with history fixed, the maximum absolute action difference after noise restoration is {max(r['max'] for r in streams.values()):.3g}. [Action check](../checks/E18-action-streams.json) · [Check of all episode-start codes](../checks/E18-replay.json) · [Review comments](../logs/E18-harness.txt)"]
    if e=='E10':
        lines+=['Final models of the Goal and Raw Students of E04, refreshed once every 8 steps. The budget is restored every episode. The violation rate is the fraction with C>B in each episode. original is the original, resample a redraw on the same history, exchange a different task with a close budget, fixed the first sample, stale the sample from one refresh earlier, and oracle the correct answer. Exchange and resample use the same replacement noise index. Exchange uses only the evidence up to the same episode and time step from a separate original record.',
        '', 'The MSE of actions and z was computed over all valid refreshes with the original history fixed, excluding the first refresh. The main comparisons are exchange−resample action MSE and resample−exchange cumulative Return. Beware of input distribution shift. The correct code is for diagnostics. Reward, cost and violation are results of separate rollouts that sustained each intervention.']
    lines+=['','Intervals are task variation from 5,000 resamples. Uncertainty over the training-seed population is not reflected.']
    review=ROOT/'logs'/f'{e}-review.txt'
    if e=='E18':
        lines+=['', '[Design review](../logs/pre-E18-review.txt) · '+('[Result review record](../logs/E18-review.txt)' if review.exists() else 'awaiting independent result review')]
    elif review.exists() and review.stat().st_size:
        lines+=['',f'[Independent review record](../logs/{e}-review.txt) · [Evidence review](../../../../research/latent_value_20261218.md)']
    def table(names,rows):
        lines.extend(['','|'+'|'.join(names)+'|','|'+'---|'*len(names)])
        for row in rows:lines.append('|'+'|'.join(map(str,row))+'|')
    methods=list(dict.fromkeys(d['method'] for d in curves))
    for sp in ['ID','OOD']:
        lines.extend(['',f'## {sp} main contrasts'])
        table(['Condition','Contrast','Metric','Difference','95% interval','Per-seed differences'],
            [(d['arm'],d['baseline'],d['metric'],fmt(d['delta']),fmt(d['low'])+' ~ '+fmt(d['high']),
                ' / '.join(fmt(d['s'+str(s)]) for s in SEEDS[e])) for d in contrasts if d['split']==sp])
        fields=list(curves[0])[4:]
        mean=[r for r in curves if r['split']==sp and r['seed']=='mean']
        if e=='E09':
            lines+=['',f'### {sp} mean over episodes 16~20']
            table(['Condition']+fields,[[m]+[fmt(sum(float(r[c]) for r in mean if r['method']==m)/5) for c in fields] for m in methods])
        else:
            lines+=['',f'### {sp} final cumulative']
            table(['Condition']+fields,[[r['method']]+[fmt(r[c]) for c in fields] for r in mean if int(r['k'])==k])
        lines+=['',f'### {sp} per-episode mean']
        table(['Condition','k']+fields,[[r['method'],r['k']]+[fmt(r[c]) for c in fields] for r in mean])
    links={m:[] for m in methods};verified=0
    for meta,rows in jobs(e):
        rec=ROOT/'reports/wandb'/(meta['id']+'.json')
        if rec.exists():
            receipt=read(rec)
            assert receipt['sha']==meta['config']['data_sha256'] and receipt['length']==len(rows)
            verified+=1
        links[meta['config']['method']].append(f"[s{meta['config']['seed']}]({link}/runs/{meta['id']})")
    axes='action_mse, valid_pct' if e=='E09' else 'cumulative_return' if e=='E17' else 'cumulative_return, mean_cost, cumulative_violation'
    lines+=['','## Local W&B','',f'In the [project]({link}), use config.comparison_suite = {e}-latent-1218 and the tag latent-value, grouped by config.method. Select X axis ID/episode or OOD/episode and {axes} of the same split. Uploads verified: {verified}/{len(methods)*len(SEEDS[e])}.']
    table(['Condition','Run links'],[(m,' · '.join(row)) for m,row in links.items()])
    path=ROOT/'reports'/f'{e}.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(path)
    ready[e]=dict(file='reports/'+path.name,completed=when,verified=total,target=total)
    chat.store(ROOT/'ready.json',ready)
    summary=['# Experiment results','', '[Registration original](../../../research/protocols/20261218_latent.md) · [Existing E04](../transfer_interventions_1217/synthesis/reports/E04.md)','']
    for exp in ('E09','E17','E10','E18'):
        if exp=='E18' and exp not in ready:
            summary.append('- E18 · [Run status](E18-status.json)')
            continue
        summary.append(f'- [{exp}](reports/{exp}.md) · '+ready[exp]['completed'] if exp in ready else f'- {exp} · [Run status](status.json)')
    (ROOT/'REPORTS.md').write_text('\n'.join(summary)+'\n')
    print(path,verified)

if __name__=='__main__':
    with (ROOT/'refresh.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for e in sys.argv[1:]:render(e)
