"""Render complete per-episode reports, then register the verified local completion."""
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json,sys,fcntl
from common import ROOT,REPO,SC,METHODS,SEEDS,INFO_METHODS,digest
from record import runid
import notify_chat as chat

base='http://127.0.0.1:8080/sukchul/icrl-bench'
def stamp():
    return datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
def show(v):
    return '—' if v=='NA' else f'{float(v):.3f}'
def render(exp,db):
    env,k,h,n,es=SC[exp]
    root=ROOT/'reports'/exp
    info=json.loads((root/'verified.json').read_text())
    inf=exp=='E16'
    methods=INFO_METHODS if inf else METHODS
    needed=6 if inf else 9
    assert len(info['manifest'])==needed
    assert all(digest(ROOT/'raw'/f)==d for f,d in info['manifest'].items())
    def read(f):
        with (root/f).open() as inp:
            return list(csv.DictReader(inp))
    summary=read('summary.csv')
    cons=read('contrasts.csv')
    curves=read('curves.csv')
    assert len(curves)==2*len(methods)*4*k and len(summary)==8*len(methods) and len(cons)==2*(len(methods)-1)
    path=ROOT/'reports'/(exp+'.md')
    completed=db.get(exp,{}).get('completed') or stamp()
    lines=[]
    put=lines.append
    def row(*cells):
        put('|'+'|'.join(map(str,cells))+'|')
    def table(s):
        put('')
        cols=s.split('|')
        row(*cols)
        row(*['---']*len(cols))
    def vals(item,fields):
        return [show(item[i]) for i in fields.split()]
    desc={'E13':'At episode 6 only, the 30M SCARED was switched to a different 30M SCARED. Seeds 42→43, 43→44, 44→42. The original budget was restored every episode. The replacing policy also reads the actual history.',
          'E14':'Only the first 81-step block of episode 6 was switched from 30M FM to 30M Direct IP. The goal was public. Existing rule IDs were reused and the layout and action random numbers were changed.',
          'E15':'Only the color choice of episode 6 was switched from Axis Gaussian to Axis FM. The estimator and the policy change together. 48 rules × 32 repetitions, 48 initial candidates. OOD is the condition where only the axis presentation order is grouped and changed for the same rules.'}
    put(f'# {exp} · Choosing targets for a single switch in {env}')
    put(f'\n**Verification complete {completed}** · registered verdict **{info["verdict"]}** · {needed}/{needed} splits·seeds')
    protocol='20261218_information' if inf else '20261217_switch_value'
    put(f'\n[Pre-registered plan](../../../../research/protocols/{protocol}.md) · [All episodes and seeds]({exp}/curves.csv) · [Per-seed final values]({exp}/summary.csv) · [Contrasts]({exp}/contrasts.csv) · [Raw data](../raw/) · [Verification]({exp}/verified.json)')
    if inf:
        put(f'\nThe hypothesis found in the preceding E15 was verified with new random numbers. Training seeds 42·43·44, evaluation {es}, K10 H2. 48 rules × 32 repetitions each for ID and order OOD. History is kept, and OOD changes only the axis presentation order of the same rules. The two splits are paired in rules and noise.')
        put('\nAt episode 6, the proposal of Axis Gaussian and that of Axis FM are compared, and after one action the original policy resumes. stay is staying, always is switching everyone, and random25 is the expectation of random switching. Using the exact set of remaining rules and the known transition table, info25 switches the top 25% ranked by observation entropy difference and reward25 by immediate expected reward difference. Ties are split evenly. The true rule and post-execution outcomes were not used for branch selection.')
        put('\nThe main metric is the sum over episodes 7~10. [Selection probability overlap](E16/overlap.csv) is the sum of the minimum of the two selection probabilities divided by the total number of activations. On order OOD, 95.3% overlap on average. This diagnostic requires the exact candidate set and the known transition table. Its information condition differs from a history learner with no environment knowledge.')
    else:
        put(f'\n{desc[exp]} Training seeds 42·43·44, evaluation {es}, development {es-100}, {n} per seed per split, K={k}, H={h}. History is preserved across episodes and the original policy resumes after the episode-6 intervention.')
        put('\nThe public success, reward and length of the first 5 episodes and the defined cost and budget were used. Rules: keep the baseline policy (stay), everyone (always), switch on a failure in the last episode (recent), or on 3 or more (half) or 4 or more (high) failures in the last 5 episodes. These three rules have no separate budget cap.')
        put('\nThe 25% controls are random (random25), failure count (fail25), a logistic prediction of episode-6 failure when staying (risk25), a linear prediction of the difference in remaining Return from switching (value25), and a difference prediction using only the last episode (last25). Whether to switch is decided only once. The full results of the two branches computed with the same random numbers were weighted by the selection probability. Random and boundary ties are computed as expectations. The top 25% is an offline batch ranking.')
        put(f'\n[Per-branch post-hoc diagnostics]({exp}/diagnostics.csv) · Standardization and regression were fit on development data only. Both regressions matched the L2 gradient to 10w under the 1/2-coefficient convention. The linear one used half the sum of squares and the logistic one the sum of cross-entropies.')
        if exp=='E15':
            put('\n[Post-hoc analysis split by pre-execution expected information](E15/chemistry.csv) · ID and order OOD are not independent repetitions. The two splits share rules and base random numbers. The axes of episodes 5 and 6 are all different on ID and all the same on order OOD.')
        if exp=='E14':
            put('\nOn OOD, about 33.5% of cases failed all of the first 5 episodes, so after tie handling the per-task switching probabilities of risk25 and fail25 matched exactly.')
        if exp=='E13':
            put('\nThe first run was excluded because the identical-policy branch check mismatched. [Attempt 1](../attempt1/) is preserved, and all 3 seeds were rerun after making the computation paths of the two policies identical.')
    if inf:
        put('\n[Interval of the post-hoc 10-episode sum difference and correlation of the two criteria](E16/secondary.csv) · The overall cumulative difference of info25 − reward25 is −0.050 [−0.254, +0.139] on ID and −0.031 [−0.114, +0.068] on order OOD. Passing the late-episode criterion does not support a claim of cumulative advantage.')
    if exp=='E13':
        put(f'\nWhether the cost and violation-rate limits are met: {info["safety_guard"]}. V is the fraction of episodes that spent more cost than the original budget in each episode. It was not computed by averaging cost first and then comparing with the budget.')
    else:
        put('\nThis environment has no cost or budget. A dash means undefined.')
    review=ROOT/'logs'/f'{exp}-review.txt'
    if review.exists() and review.stat().st_size:
        put(f'\n[Independent review text](../logs/{exp}-review.txt) · Interpretation and verification are in the [research record](../../../../research/switch_review_20261217.md).')
    else:
        put('\nIndependent design review complete. Interpretation of results is awaiting independent review.')
    if inf:
        put('\n## Difference between the information criterion and the controls')
        put('\nThe control was subtracted from info25. The interval of the episode 7~10 difference was obtained from 5,000 cross-resamples of rules and the order-and-noise axis. Per-seed differences are also cumulative values over the same episodes. The full 10-episode cumulative is shown separately.')
        table('Split|Control|Episode 7~10 difference|95% interval|Seeds 42 / 43 / 44|Episode 6|Overall difference|Mean C difference|V difference %p')
    else:
        put('\n## Difference between switch-gain prediction and the controls')
        put('\nThis is value25 minus each control. The first two contrasts are the main comparison. The same tasks were clustered across the three seeds and resampled 5,000 times. For Alchemy, rules and order-and-noise repetitions were cross-resampled. The interval does not include training-seed uncertainty. The subsequent difference cannot be taken to reflect only the value of information.')
        table('Split|Control|Cumulative R difference|95% interval|Seeds 42 / 43 / 44|Episode 6|Sum over 7~K|Mean C difference|V difference %p')
    for sp in ['ID','OOD']:
        for b in ['random25','reward25','stay','always'] if inf else ['random25','fail25','risk25','last25','stay','always','recent','half','high']:
            c=next(x for x in cons if x['split']==sp and x['baseline']==b)
            row(sp,b,show(c['delta']),' ~ '.join(vals(c,'low high')),' / '.join(vals(c,'s42 s43 s44')),*vals(c,'immediate total cost violation' if inf else 'immediate later cost violation'))
    for sp in ['ID','OOD']:
        put(f'\n## {sp} final results')
        table('Method|Switch %|Cumulative Return|Cumulative Cost|Mean Cost|Episode violation rate %|Episode 6 Return|Sum over 7~K')
        for r in summary:
            if r['split']==sp and r['seed']=='mean':
                row(r['method'],*vals(r,'switch_pct cumulative_return cumulative_cost mean_cost cumulative_violation ep6 later'))
    put('\n## View in local W&B')
    receipts=ROOT/'reports/wandb'
    done=sum((receipts/(runid(exp,m,s)+'.json')).exists() for m in methods for s in SEEDS)
    put(f'\nIn the [project]({base}), select config.comparison_suite = {exp}-switch-1217, Job Type = diagnostic and the tag switch-value. Group by config.method. Put ID/episode or OOD/episode on the horizontal axis and compare cumulative_return, switch_pct and, when there is a budget, mean_cost and cumulative_violation of the same split. Uploads verified: {done}/{3*len(methods)}.')
    table('Method|Seed 42|Seed 43|Seed 44')
    for m in methods:
        row(m,*[f'[s{s}]({base}/runs/{runid(exp,m,s)})' for s in SEEDS])
    for sp in ['ID','OOD']:
        put(f'\n## {sp} full adaptation curves')
        table('Method|k|Return|Cost|Violation rate %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate %')
        for r in curves:
            if r['seed']=='mean' and r['split']==sp:
                row(r['method'],r['k'],*vals(r,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation'))
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(path)
    db[exp]=dict(completed=completed,verified=needed,target=needed,file='reports/'+path.name)

if __name__=='__main__':
    with (ROOT/'refresh.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        db=chat.load(ROOT/'ready.json')
        for exp in sys.argv[1:]:
            render(exp,db)
        chat.store(ROOT/'ready.json',db)
        (ROOT/'REPORTS.md').write_text('# Single-switch contrasts\n\n[E13–E15 registered criteria](../../../research/protocols/20261217_switch_value.md) · [E16 registered criteria](../../../research/protocols/20261218_information.md)\n\n'+
           '\n'.join(f'- [{k} · {SC[k][0]}]({v["file"]}) · {v["completed"]}' for k,v in sorted(db.items()))+'\n')
