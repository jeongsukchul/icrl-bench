"""Read verified E22 data and render the full local report and publication links."""
import datetime,os
from zoneinfo import ZoneInfo
from settings import *
from tables import read_rows
from publish_results import LINK,SUITE,jobs


def render():
    integrity()
    valid=read(REPORT/'verified.json')
    assert valid['inputs']==sha(ROOT/'checks/inputs.json')
    assert read(REPORT/'independent.json')['checked']
    for folder,files in [(REPORT,valid['tables']),(ROOT/'raw',valid['files']),(REPORT,read(REPORT/'supplement.json'))]:
        for f,h in files.items(): assert sha(folder/f)==h
    assert len(valid['files'])==20
    ready=read(ROOT/'ready.json')
    now=datetime.datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    when=ready.get('E22',{}).get('completed',now)
    verdict=' · '.join(k+' '+v for k,v in valid['verdict'].items())
    review=ROOT/'checks/E22-review.md'
    status='[Fable high result review](../checks/E22-review.md)' if review.is_file() and review.stat().st_size else 'awaiting independent review of results'
    def rows(name):return read_rows(REPORT/(name+'.csv'))
    curves=rows('curves')
    checks=rows('checks')
    details=rows('discovery')
    def fmt(v,d=4):return f'{float(v):.{d}f}'
    def avg(records,*keys):
        return [fmt(np.mean([float(r[k]) for r in records])) for k in keys]
    doc=['# E22 · DarkPoint · Gaussian with first-action variance matched, and FM','',
       f'**Verification complete {when}** · **{verdict}** · 20/20 bundles, no missing seeds','',
       '[Pre-registration](../../../../research/protocols/20261218_action_match.md) · [Auxiliary diagnostics](../../../../research/protocols/20261218_action_readback.md) · [Design review](../checks/design.md) · '+status,'',
       'The frozen Goal Teacher and 5 pairs of existing estimators were used. Training seeds 42–46, new evaluation seed 2026122322, 512 shared tasks each for ID and OOD. K=20, H=75. History was kept across episodes and the budget was restored every episode. The episode violation rate is the fraction with C>B. There is no new training. The actual evaluation transitions total '+format(sum(int(r['transitions']) for r in details),',')+'.','',
       '[All episodes per seed](E22/curves.csv) · [Contrasts](E22/contrasts.csv) · [Variance diagnostics](E22/checks.csv) · [Raw data](../raw/) · [Verification](E22/independent.json)','',
       'Episodes 1–5 are all Gaussian. Tasks that found the goal by episode 5 continued to run with Gaussian. The remaining tasks kept the given method for episodes 6–20 and drew one new sample at the start of each episode. All four methods were rolled out directly.','',
       '- GG is the default Gaussian and GateFM is FM Euler 16.',
       '- ActionG adjusted the code residual around the Gaussian mean and then ran the existing decoder and actor.',
       '- HeadG kept the default Gaussian and, at every step, scaled up the difference between the actor pre-tanh mean and the mean computed from the central code. It is an auxiliary control that changes the policy output.','',
       'The two adjustment methods each drew 256 from the same public observation and history and matched the two-axis variance sum of the first action a = tanh(μ + σ ε) to FM. The 256 for checking and the execution random numbers were drawn separately. Both methods reference the variance of FM. This check covers only the variance magnitude at episode start. Direction, distribution shape, mean and subsequently visited states can differ.','']
    if (REPORT/'summary.png').exists():doc+=['![E22 results](E22/summary.png)','']
    def table(head,body):
        doc.extend(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|'])
        for line in body: doc.append('|'+'|'.join(map(str,line))+'|')
        doc.append('')
    def capture(d):
        return [d['method'],d['k'],*[fmt(d[k])+('%' if 'violation' in k else '') for k in
                  ('reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')]]
    header=['Method','k','Return','Cost','Violation rate','Cumulative Return','Cumulative Cost','Mean Cost','Cumulative episode violation rate']
    def per_split(sp):
        return [r for r in curves if r['split']==sp and r['seed']=='mean']
    for sp in SPLITS:
        doc+=['## '+sp+' · 20-episode results','']
        table(header,[capture(r) for r in per_split(sp) if r['k']=='20'])
    doc+=['## Difference of GateFM minus the controls','',
          'R is cumulative Return, C is per-episode mean Cost, and V_pp is the episode violation rate difference (%p). These are central 95% intervals from 5,000 cross-resamples of training seeds and tasks. The main contrast is GateFM − ActionG on OOD. The safety verdict is based on point estimates, and exposure time also shortens on early success.','']
    table(['Split','Contrast','Metric','Difference','95% interval','Seeds 42 / 43 / 44 / 45 / 46'],
        ([r['split'],r['base'],r['metric'],fmt(r['delta']),fmt(r['low'])+' ~ '+fmt(r['high']),
          ' / '.join(fmt(r['s'+str(s)]) for s in SEEDS)] for r in rows('contrasts')))
    doc+=['## First-action variance verified with independent samples','',
        'The target is the late 15 episodes of tasks not found by episode 5. The conditional variance of FM was recomputed for each history of the adjusted G. The ratio is G/F. In each split, the match criterion is that the median and the ratio of sums are both 0.90–1.10, at most 5% hit the upper or lower limit, and invalid is 0. tanh(μ) excludes the noise of the actor itself.','']
    for title,items in [('Episodes 6–20 · history each visited',checks),('Episode 6 · fully identical early history',rows('k6'))]:
        doc+=['### '+title,'']
        table(['Split','Method','Start count','G','FM','Median ratio','Ratio of sums','Interquartile range','Within range %','Median scale','Limit %','No solution found %','Invalid','tanh(μ) ratio'],
           ([r['split'],r['method'],r['n'],*[fmt(r[f]) for f in ('vg','vf','median','ratio')],
             fmt(r['q25'])+' ~ '+fmt(r['q75']),*[fmt(r[f]) for f in ('within','scale','boundary','no_bracket')],r['invalid'],
             fmt(r['meanvar'])] for r in items if r['seed']=='pooled'))
    doc+=['### Episodes 6–20 · direction and saturation','',
        'Saturation is the share of coordinates whose absolute action exceeds 0.95. Clipping is the share of coordinates the decoder clipped. Histories with no solution on the scale grid were also included with the nearest scale.','']
    table(['Split','Method','x ratio','y ratio','Mean action distance','G saturation %','FM saturation %','G code norm','FM code norm','G clipping %','FM clipping %'],
           ([r['split'],r['method'],*[fmt(r[f]) for f in ('x_ratio','y_ratio','mean_distance','g_sat','f_sat','g_norm','f_norm','g_clip','f_clip')]]
             for r in checks if r['seed']=='pooled'))
    doc+=['## Exploration and actual actions','',
        '[Per-seed records](E22/discovery.csv) · [Episode 6 diagnostics](E22/k6.csv) · [Actual actions per episode and 15 steps](E22/executed.csv)','',
        'The late first-discovery rate and late R were measured on tasks not found by episode 5, and the repeat-success count on tasks that had been found by episode 5. Execution variance gathers the actual environment inputs of not-found tasks, computes the variance sum per seed, and weights seeds equally. Per-task mean differences, visited states and early termination also have an effect.','']
    def parts(items):
        for sp in SPLITS:
            for m in METHODS:
                yield sp,m,[r for r in items if (r['split'],r['method'])==(sp,m)]
    table(['Split','Method','Found by episode 5 %','Found by episode 20 %','Late first discovery %','Late R','Repeat successes','Episode 6 first-action variance','Late overall variance','Overall Cost/step'],
        ([sp,m,*avg(rs,'hit5','hit20','new_hit','tail_r','repeat','step6_var','act_var','cost_per_step')] for sp,m,rs in parts(details)))
    windows=('1-15','16-30','31-45','46-60','61-75')
    table(['Split','Method',*windows],([sp,m,*[avg([r for r in rs if r['window']==w],'act_var')[0] for w in windows]]
         for sp,m,rs in parts([v for v in rows('executed') if v['k']=='6-20'])))
    for sp in SPLITS:
        doc+=['## '+sp+' · all episodes','']
        table(header,map(capture,per_split(sp)))
    doc+=['## Reproducibility','',
      'The initial development replay produced a path different from E20 because of a numerical difference in the first action. After separating the correction operation, the reward, cost and length, candidate codes and random numbers of the existing 256 tasks were reproduced. Only the corrected implementation was used for the main evaluation. The early actions and public history of every actual branch and the episode-6 starting candidates were verified.','',
      '[Development checks](../checks/replay.json) · [Initial difference](../checks/dev1/comparison.json) · [Cause review](../checks/dev-review.md) · [Weights](../checks/weights.json) · [Evaluation overlap check](../checks/goal_overlap.json)','']
    links={m:[] for m in METHODS}
    uploaded=0
    for meta,run in jobs():
        c=meta['config']
        rec=ROOT/'reports/wandb'/(meta['id']+'.json')
        if rec.exists():
            assert read(rec)['sha']==c['data_sha256'] and read(rec)['length']==20
            links[c['method']].append(f"[s{c['seed']}]({LINK}/runs/{meta['id']})")
            uploaded+=1
        else: links[c['method']].append(f"s{c['seed']} waiting")
    doc+=['## Local W&B','',f'[Project]({LINK}) · {uploaded}/20 confirmed. config.comparison_suite = {SUITE}, config.experiment_id = E22, job_type = eval. Group by config.method and select ID/episode and OOD/episode as the X axis. Compare cumulative_return, mean_cost and cumulative_violation of the same split. ratio and median are summaries of the whole late check of the two corrected arms and exist only in the last row.','']
    table(['Method','Confirmed runs'],[(m,' · '.join(links[m])) for m in METHODS])
    path=ROOT/'reports/E22.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(doc)+'\n')
    tmp.replace(path)
    ready['E22']=dict(file='reports/E22.md',completed=when,verified=20,target=20)
    store(ROOT/'ready.json',ready)
    (ROOT/'REPORTS.md').write_text('# E22 · DarkPoint\n\n[Results and all episodes](reports/E22.md) · '+when+' · '+verdict+'\n')
    print(when,verdict,uploaded)
if __name__=='__main__':
    os.umask(0o077)
    render()
