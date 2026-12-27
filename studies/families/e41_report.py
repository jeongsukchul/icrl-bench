"""E41 numerical checks, paired comparisons, report and W&B series."""
import csv
import hashlib
import json
import sys
from functools import lru_cache
import numpy as np
from e40_data import RULES, posterior, counts
from e41_data import NEW, ES, DRAWS, SEEDS, BASE, METHODS, EST, benchmarks, replay
from results import ROOT, LINK, rid, outdir, write

D = outdir('E41')
SPLITS = ('ID','OOD')
SETS = ('Dev','New')


def score(a,p):
    optimal = p>.5
    ok = a==optimal[:,None]
    paired = (ok[::2]&ok[1::2]).mean()
    success = np.where(a,p[:,None],1-p[:,None]).mean()
    return dict(success=success,paired=paired,optimal=ok.mean())


@lru_cache(None)
def verify(seed):
    with np.load(ROOT/f'raw/E41-{seed}.npz') as f:
        raw = dict(f)
    assert int(raw['seed'])==seed and int(raw['eval_seed'])==NEW
    assert all(np.isfinite(v).all() for v in raw.values())
    test,r = benchmarks()
    assert np.array_equal(raw['test'],test) and np.array_equal(raw['rule'],r)
    assert np.array_equal(raw['goal'],replay(seed)[-1])
    # Recompute posteriors by multiplying failure likelihoods for each actual visit.
    w = np.ones((len(r),16))
    w[r>0,:4] = 3
    w[r>0,8:12] = 3
    for col in test[0].T:
        w[np.arange(len(r)),col] *= np.where(r==2,.4,0)
    w /= w.sum(1,keepdims=True)
    for order in test:
        np.testing.assert_allclose(w,posterior(order,r))
    p = w[:,8:].sum(1)
    np.testing.assert_allclose(p[::2]+p[1::2],1)
    assert np.all(raw['Exact']==(p>.5)[None,:,None])
    cnt = (counts(test[0])==0).reshape(len(r),2,8).sum(-1)
    assert np.all(raw['Count']==(cnt[:,1]>cnt[:,0])[None,:,None])
    with np.load(ROOT/f'raw/E40-{seed}.npz') as old:
        for name in BASE[3:]:
            assert np.array_equal(raw[name][:,:768,0],old[name]>0)
    stats = {}
    for name in METHODS:
        a = raw[name]
        assert a.shape[:2]==(2,len(r)) and a.shape[2] in (1,DRAWS) and a.dtype==bool
        if name not in BASE:
            assert raw[name+'_loss'].shape==(600,)
            assert (ROOT/f'models/E41/s{seed}/{name}.msgpack').stat().st_size>100
        if name+'_pre' in raw:
            assert raw[name+'_pre'].shape==(1000,)
        for i,sp in enumerate(SPLITS):
            for s,subset in enumerate(SETS):
                for j,rule in enumerate(RULES):
                    mask = ((np.arange(len(r))>=768)==s)&(r==j)
                    val = score(a[i,mask],p[mask])
                    if name+'_flip' in raw:
                        flips = raw[name+'_flip'][i,mask]
                        val['change'] = (flips!=a[i,mask]).mean()
                        val['flipped_paired'] = score(flips,p[mask])['paired']
                    if name+'_cells' in raw:
                        cells = raw[name+'_cells'][i,mask]
                        assert cells.max()<16 and cells.shape[1]==DRAWS
                        freq = np.eye(16)[cells].mean(1)
                        val['cell_tv'] = .5*np.abs(freq-w[mask]).sum(1).mean()
                        val['unsupported'] = (freq*(w[mask]==0)).sum(1).mean()
                    stats[name,subset,sp,rule] = val
    return raw,stats


def jobs41(seeds=SEEDS):
    for seed in seeds:
        raw,stats = verify(seed)
        for name in METHODS:
            rows=[]
            if name+'_pre' in raw:
                for i,v in enumerate(raw[name+'_pre'].reshape(20,50).mean(1)):
                    rows.append({'pretrain/updates':(i+1)*50,'pretrain/loss':float(v)})
            if name+'_loss' in raw:
                for i,v in enumerate(raw[name+'_loss'].reshape(12,50).mean(1)):
                    rows.append({'train/updates':(i+1)*50,'train/bc':float(v)})
            row = {}
            for sub in SETS:
                for sp in SPLITS:
                    prefix = ('' if sub=='New' else 'Dev_')+sp
                    for rule in RULES:
                        for k,v in stats[name,sub,sp,rule].items():
                            row[f'{prefix}/{rule}_{k}']=float(v)
            rows.append(row)
            cfg=dict(experiment_id='E41',comparison_suite='family-1218-E41',comparison_variable='method',
                     baseline='History',method=name,task='Two-region',attempt=1,seed=seed,
                     eval_seed=NEW,development_seed=ES,history_length=8,pairs_per_rule=64,
                     draws=raw[name].shape[2],batch=128,policy_updates=600 if name not in BASE else 0,
                     representation='raw' if name.startswith('Raw') else ('z' if name.startswith('Z') else 'control'),
                     pretrain_updates=1000 if name+'_pre' in raw else 0,
                     source='E40' if name in BASE else 'E41',training_budget='E40 offline replay, no new transitions',
                     data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
            yield dict(id=rid('E41',name,seed),name=f'E41 · {name} · s{seed}',job_type='diagnostic',
                       group='E41 · Two-region estimators',config=cfg,
                       tags=['family-1218','icrl-comparison','E41','two-region',name]),rows


def collect():
    data = [verify(seed)[1] for seed in SEEDS]
    def vec(m,sp='OOD',rule='Repeat',metric='paired',subset='New'):
        return 100*np.array([s[m,subset,sp,rule][metric] for s in data])
    main = 'ZFMMean'
    controls = ['History','ZGMM4Mean']
    deltas = [vec(main)-vec(c) for c in controls]
    safety = [(vec(main,rule='Weighted',metric='success')-vec(c,rule='Weighted',metric='success')).mean() for c in controls]
    verdict='inconclusive'
    if all(d.mean()>=5 and d.min()>0 for d in deltas) and min(safety)>=-.5:
        verdict='candidate for further validation'
    elif any(d.max()<=0 for d in deltas):
        verdict='ZFMMean advantage rejected in this setting'
    with (D/'by_seed.csv').open('w') as f:
        fields = ['success','optimal','paired','change','flipped_paired','cell_tv','unsupported']
        w = csv.writer(f)
        w.writerow(['seed','method','set','split','rule',*fields])
        for seed,s in zip(SEEDS,data):
            for k,v in s.items():
                w.writerow([seed,*k,*[v.get(a,'') for a in fields]])
    lines = [f'# E41 · Two-room single choice · {verdict}','',
        'The primary metric is the fraction of pairs in which the optimal choice was made for both symmetric histories on the new repeat-visit OOD. Success probability is the posterior mass of the chosen room. Even for the same choice, it is 51.300% if optimal under the repeat condition and 48.700% otherwise. Both metrics are in %.',
        '', '|Baseline vs ZFMMean|42 diff|43 diff|44 diff|Mean diff|Weighted OOD success diff|',
        '|---|---:|---:|---:|---:|---:|']
    for c,d,g in zip(controls,deltas,safety):
        lines.append(f'|{c}|'+''.join(f'{a:+.3f}|' for a in [*d,d.mean(),g]))
    lines += ['','Differences are ZFMMean minus the baseline, in %p. The re-validation criterion is, for each of the two baselines, a mean of +5%p, all three seeds positive, and a weighted OOD success-rate drop within 0.5%p. It is rejected if all three seeds are at or below 0 against either baseline. Everything else is inconclusive.',
        '', 'Evaluation seed 2026122441, 64 pairs per rule, 384 histories each for ID and for the OOD that groups visit order by room. Visit-count vectors from training and the E40 evaluation were excluded. The development table below reuses 2026122440, 128 pairs per rule, 768 histories per split. The two splits are the same data with only the order changed. One choice is made after 8 failures. Seeds 42·43·44 are weighted equally. Cost and cumulative rollouts are not defined.',
        '', '## Methods',
        '', 'Clock is left, Count is the number of unvisited cells, Exact is the optimal formula. History, VAE, Swap and the exact posterior-probability token Posterior are the E40 policies. PosteriorDraw gives one sample from the posterior. Memory is per-position visit counts, Random is an untrained encoder, RewardAE is a deterministic reward reconstructor, and ZMLP is an MLP over the flattened history.',
        '', 'Raw is a 16-cell one-hot, Z is an 8-dimensional fixed code. The true cell is used as the label only at training time, when the goal is observable. Point is MSE, Gaussian is diagonal covariance, GMM4 has 4 components, FM is Euler 16, and CrossFM attends to the history tokens at every integration step. Categorical is per-cell probabilities. Mean is the single mean of 16 samples, Moment is a full-covariance Gaussian sample computed from 16, and Projected and Compatible project onto all cells and onto cells compatible with the observations, respectively. Single-sample policies are averaged over 32 repeats. All conditions use the same history Transformer architecture for the action decision.',
        '', 'G/F are Gaussian/FM. Align is goal alignment, NCE is contrastive training, Obs is visit-count reconstruction, Mem is visit-count input, and Both combines Obs and Mem. This task has no hazard information or episode transitions. Conditions that additionally train the estimator use 1000 updates; BC uses 600 updates as in E40.',
        '', '[Registered text](E41/registered.md) · [Full per-seed results](E41/by_seed.csv) · [Training curves](E41/training.csv) · [Design review](../checks/E41-design.md) · [Local W&B]('+LINK+') · [Direct links per method](E41/links.md)']
    for sub in ('New','Dev'):
        title = 'New evaluation' if sub=='New' else 'E40 development evaluation'
        lines += ['', f'## {title}', '', 'Each cell is success probability / fraction of pairs optimal on both left and right.',
                 '', '|Method|ID uniform|ID weighted|ID repeat|OOD uniform|OOD weighted|OOD repeat|','|---|---:|---:|---:|---:|---:|---:|']
        for m in METHODS:
            row = []
            for sp in SPLITS:
                for rule in RULES:
                    values = [vec(m,sp,rule,k,sub).mean() for k in ('success','paired')]
                    row.append('%.3f / %.2f'%tuple(values))
            lines.append('|'+m+'|'+'|'.join(row)+'|')
    lines += ['', '## Token swap and sample diagnostics on the new repeat OOD','',
              'The fraction of decisions that changed when the token of the opposite history was inserted, and the pair-optimal rate after the swap. TV is the total variation distance between 32 samples read as nearest goals and the theoretical posterior. It includes error from the finite sample size. It is reported only for the raw samples of the base estimators. Point repeats the same point.','',
              '|Method|Choice changed %|Pair % after swap|TV|','|---|---:|---:|---:|']
    for m in METHODS[3:]:
        vals=[s[m,'New','OOD','Repeat'] for s in data]
        tv = f"{np.mean([v['cell_tv'] for v in vals]):.4f}" if 'cell_tv' in vals[0] else '—'
        lines.append(f"|{m}|{vec(m,metric='change').mean():.2f}|{vec(m,metric='flipped_paired').mean():.2f}|{tv}|")
    with (D/'training.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['method','seed','stage','updates','mean_loss_last_50'])
        for meta,rows in jobs41():
            for row in rows[:-1]:
                w.writerow([meta['config']['method'],meta['config']['seed'],next(iter(row)).split('/')[0],*row.values()])
    links=['# E41 · Local W&B','',f'In the [project]({LINK}), filter by config.experiment_id=E41, diagnostic. Group by config.method and look at OOD/Repeat_paired, ID/Repeat_success, OOD/Repeat_change. Use train/updates with train/bc, and pretrain/updates with pretrain/loss. Mean and the like share the same base estimator training.','']
    for m in METHODS:
        links.append('- '+m+' '+' '.join(f'[s{s}]({LINK}/runs/{rid("E41",m,s)})' for s in SEEDS))
    (D/'links.md').write_text('\n'.join(links)+'\n')
    (D/'draft.md').write_text('\n'.join(lines)+'\n')
    hashes = {f'E41-{s}.npz':hashlib.sha256((ROOT/f'raw/E41-{s}.npz').read_bytes()).hexdigest() for s in SEEDS}
    write(D/'check.json',verdict=verdict,runs=len(METHODS)*3,sha256=hashes)
    print('\n'.join(lines[:8]))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect()
    elif sys.argv[1]=='upload':
        from e40_stream import main
        subset = tuple(map(int,sys.argv[2:])) or SEEDS
        main(lambda:jobs41(subset))
