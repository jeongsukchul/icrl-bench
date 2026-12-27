"""Paired Push results. Previously verified E89 rows keep their original run identities."""
from functools import lru_cache
import json
import numpy as np
from prefix_spec import SEEDS, SPLITS, ROOT, digest, modeldir, out, raw
from prefix_report import load as prior
from results import curves, csvout
from shape_publish import package, report
from commit_report import metrics
from push91 import SPEC, CHECKS, OLD, DIAG, NEW, ES, UNIT, CENTER

ALL = OLD+DIAG+NEW
DIR = out(91)
ID = 'E91'
BASE = 'FMStudent'


def file(s,m,sp):
    return raw(89 if m in OLD else 91,s,m,sp)


@lru_cache(None)
def read(s,m,sp):
    f = file(s,m,sp)
    if m in OLD:
        hashes = json.loads((out(89)/'check.json').read_text())['sha256']
        assert digest(f)==hashes[f.name]
        d = prior(89,s,m,sp)
    else:
        with np.load(f) as src:
            d = dict(src)
        assert (d['method'], d['split'], d['seed'], d['eval_seed']) == (m,sp,s,ES)
        assert d['protocol']==digest(SPEC)
        assert d['codes'].shape==(50,10,2) and np.isfinite(d['codes']).all()
        if 'Truth' in m:
            np.testing.assert_allclose(d['codes']*UNIT+CENTER,d['world'][:,:,3:5],atol=1e-6)
        if m=='SawyerTruth' and s!=42:
            np.testing.assert_array_equal(read(42,m,sp)['reward'],d['reward'])
    for k in ('reward','length','success'):
        assert d[k].shape==(50,10)
    assert np.isfinite(d['reward']).all() and (d['length']==500).all()
    assert np.isin(d['success'],[0,1]).all()
    if m!='DPTFull' or s!=42:
        np.testing.assert_array_equal(read(42,'DPTFull',sp)['world'],d['world'])
    return d


def swap(s):
    with np.load(ROOT/'raw'/f'E91-{s}-swap.npz') as d:
        assert d['seed']==s and d['protocol']==digest(SPEC)
        u,v = d['Sawyer']
        for m in ('FMStudent','BC','Adapt','Sawyer'):
            a,b = d[m]
            assert a.shape==(5,160,4)
            for phase,cond in [('episode1',d['ts'][None,:]<500),
                               ('approach',d['phase']==0),('lower',d['phase']==1),
                               ('push',d['phase']==2)]:
                ok = np.broadcast_to(cond,a.shape[:2])
                assert ok.any()
                yield dict(seed=s,method=m,phase=phase,n=int(ok.sum()),
                           response=float(np.linalg.norm((a-b)[ok],axis=-1).mean()),
                           action_mse=float(np.square((a-u)[ok]).mean()),
                           relation_mse=float(np.square(((a-b)-(u-v))[ok]).mean()))


def runs(partial=False):
    def entry(s,m,kind,rows):
        meta,_ = package(ID,'Push goal control',BASE,m,s,rows,
            eval_seed=ES,K=10,H=500,trials_per_split=50,retained_history=True,
            required_baselines=['DPT','ASTEROID'],evaluation_protocol=SPEC.name,
            environment='ML1 push-v3',protocol_sha=digest(SPEC),addendum_sha=digest(CHECKS),
            source='E89 Full paired reuse' if m in OLD else 'E91',
            privileged='Truth' in m,shared_reference=m=='SawyerTruth')
        meta['job_type']=kind
        if kind!='eval':
            meta['id']+=kind
        meta['tags']+=['goal-control','compare-fm-gaussian']
        meta['config'].update(comparison_suite='E91-Push',comparison_variable='controller_estimator',
            training_budget='E89 fixed estimator; BC and Adapt each 4000x64 with shared 2000, Adapt 45000 new steps; DPT/ASTEROID E89 Full reuse',
            updates=rows[-1].get('train/updates',0))
        return meta,rows
    for s in SEEDS:
        for m in ('BC','Adapt'):
            ckpt = modeldir(91,s)/(m+'.msgpack')
            cfg = json.loads(ckpt.with_suffix('.json').read_text())
            assert cfg['protocol']==digest(SPEC) and cfg['sha']==digest(ckpt)
            assert cfg['rows'][-1]['train/updates']==4000
            yield entry(s,m,'train',cfg['rows'])
        for m in ('FMStudent','BC','Adapt','Sawyer'):
            rows=[{'diag/'+k:r[k] for k in ('n','response','action_mse','relation_mse')} |
                  {'diag/phase':i} for i,r in enumerate(x for x in swap(s) if x['method']==m)]
            yield entry(s,m,'diagnostic',rows)
        for m in ALL:
            if partial and not all(file(s,m,sp).exists() for sp in SPLITS):
                continue
            rows=[{} for _ in range(10)]
            for sp in SPLITS:
                v=curves(metrics(read(s,m,sp)))
                for i,row in enumerate(rows):
                    row[sp+'/episode']=i+1
                    row.update({sp+'/'+k:float(val[i]) for k,val in v.items()})
            yield entry(s,m,'eval',rows)


def upload():
    from e40_stream import main
    def missing():
        for meta,rows in runs(True):
            receipt=ROOT/'reports/wandb'/(meta['id']+'.json')
            if not receipt.exists():
                yield meta,rows
    main(missing)


def decision(delta,lo,hi,wins,guard,success):
    if hi<500 or guard < -500:
        return 'practically rejected'
    if delta>=500 and lo>0 and wins>=2 and guard>=-500 and success>=0:
        return 'follow-up candidate'
    return 'on hold'


def status():
    import datetime
    import re
    import time
    pending=[]
    for s in SEEDS:
        for m in DIAG+NEW:
            if m=='SawyerTruth' and s!=42:
                continue
            logs=sorted((ROOT/'logs').glob(f'E91-{m}-{s}-a*.log'))
            text=logs[-1].read_text() if logs else ''
            done=sum(file(s,m,sp).exists() for sp in SPLITS)
            if done==2:
                continue
            if len(logs)>=2 and logs[-1].with_suffix('.rc').exists():
                raise RuntimeError(f'Failed after retry: {logs[-1]}')
            if logs and time.time()-logs[-1].stat().st_mtime>1800:
                raise RuntimeError(f'Stale: {logs[-1]}')
            ticks=re.findall(r'(ID|OOD) (\d+) ([0-9.]+) seconds',text)
            n=done*10
            eta='—'
            if ticks:
                sp,k,t=ticks[-1]
                n=max(n,int(k)+10*(sp=='OOD'))
                eta=round(float(t)/int(k)*(20-n)/60,1)
            pending.append((m,s,n,eta))
    stamp=str(datetime.datetime.now().replace(microsecond=0))
    lines=['# E91 · Push',stamp,'','Per-seed jobs complete '+str(31-len(pending))+'/31. SawyerTruth is computed only once.',
           '','|Method|Seed|Episodes done / 20|Estimated time left (min)|','|--|--:|--:|--:|']
    lines.extend(f'|{m}|{s}|{n}|{eta}|' for m,s,n,eta in pending)
    (DIR/'progress.md').write_text('\n'.join(lines)+'\n')
    print(stamp,len(pending),'pending',flush=True)
    if pending:
        raise SystemExit(3)


def build():
    assert digest(SPEC)==digest(DIR/'registered.md') and digest(CHECKS)==digest(DIR/'checks.md')
    assert len(ALL)==len(set(ALL))==16
    assert decision(500,1,600,2,-500,0)=='follow-up candidate'
    assert decision(499,1,499,3,1,1)=='practically rejected'
    assert decision(501,0,600,2,-500,1)=='on hold'
    assert decision(501,1,600,2,-501,1)=='practically rejected'
    audit=[row for s in SEEDS for row in swap(s)]
    csvout(DIR/'swap.csv',audit)
    table=['|Split|Method|Cumulative Return|Mean Cost|Violation rate|Episode success rate %|Discovery rate %|',
           '|--|--|--:|--:|--:|--:|--:|']
    ep=['# E91 · episodes 1–10 and cumulative metrics','',
        '|Split|Seed|Method|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation rate|Success rate %|Cumulative mean success rate %|Discovery rate %|',
        '|--|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
    ret={}; hit={}
    paths=[ROOT/'raw'/f'E91-{s}-swap.npz' for s in SEEDS]
    for sp in SPLITS:
        for s in SEEDS:
            # At t=0 the public prefix is empty, so FM codes must match across controllers.
            for m in ('SawyerFM','BCFM','AdaptFM'):
                np.testing.assert_allclose(read(s,m,sp)['codes'][:,0],
                    read(s,'FMStudent',sp)['codes'][:,0],atol=1e-5)
        for m in ALL:
            ds=[read(s,m,sp) for s in SEEDS]
            paths.extend(file(s,m,sp) for s in SEEDS)
            ret[sp,m]=np.stack([d['reward'].sum(1) for d in ds])
            hit[sp,m]=np.stack([d['success'].mean(1)*100 for d in ds])
            both={k:np.concatenate([d[k] for d in ds]) for k in ('success','length','reward')}
            for s,d in zip((*SEEDS,'all'),[*ds,both]):
                v=curves(metrics(d))
                for i in range(10):
                    ep.append(f"|{sp}|{s}|{m}|{i+1}|{v['return'][i]:.3f}|—|—|{v['cumulative_return'][i]:.3f}|—|—|—|{v['success'][i]:.3f}|{v['mean_success'][i]:.3f}|{v['discovered'][i]:.3f}|")
            table.append(f"|{sp}|{m}|{ret[sp,m].mean():.3f}|—|—|{hit[sp,m].mean():.3f}|{v['discovered'][-1]:.3f}|")
    assert len(paths)==len(set(paths))==99
    (DIR/'episodes.md').write_text('\n'.join(ep)+'\n')
    idx=np.random.default_rng(ES).integers(50,size=(2000,50))
    def compare(m,base,sp):
        d=ret[sp,m]-ret[sp,base]
        lo,hi=np.quantile(d.mean(0)[idx].mean(1),[.025,.975])
        vals=d.mean(1)
        return dict(method=m,baseline=base,split=sp,delta=d.mean(),lo=lo,hi=hi,
            wins=int((vals>0).sum()),success_pp=(hit[sp,m]-hit[sp,base]).mean(),
            **{f'seed{s}':v for s,v in zip(SEEDS,vals)})
    rows=[compare(m,b,sp) for sp in SPLITS for m in ALL for b in
          ('DPTFull','ASTEROIDFull','FM1Full','FMStudent','BCFM','BCPoint','BCGaussian',
           'AdaptPoint','AdaptGaussian') if m!=b]
    csvout(DIR/'paired.csv',rows)
    def contrast(m,b):
        r=compare(m,b,'OOD')
        di=compare(m,b,'ID')['delta']
        v=decision(r['delta'],r['lo'],r['hi'],r['wins'],di,r['success_pp'])
        return v, (f"**{m} − {b} · {v}**. OOD ΔReturn {r['delta']:+.2f}, 95% task interval [{r['lo']:+.2f}, {r['hi']:+.2f}], {r['wins']}/3 positive. OOD episode success rate {r['success_pp']:+.3f}%p, ID ΔReturn {di:+.2f}.")
    verdict,primary=contrast('BCFM','FMStudent')
    lines=['# E91 · Meta-World Push · separating goal estimation and control','',primary,'',
        'Secondary '+contrast('AdaptFM','BCFM')[1],'',
        'Training seeds 42·43·44, evaluation 2026122461, 50 tasks each for ID·OOD, K=10 H=500. Public history kept across episodes. Cost and budget are not defined. Exploratory results that reuse the E89 evaluation tasks. With 2,000 paired task resamples after averaging over 3 seeds, training-seed uncertainty is not included. A practical rejection does not mean equivalence.','',
        '[All episodes and seeds](E91/episodes.md) · [per-seed paired differences](E91/paired.csv) · [action-swap diagnostic](E91/swap.csv) · [registration corrections](E91/checks.md) · [design review](../checks/E91-design.md)','',
        'Full reuses the original E89 results. DPT and ASTEROID output actions directly from the public history. Only ASTEROID collected an additional 880k transitions. FMStudent fixes a sample of the existing FM1Full during the episode. SawyerFM is a hand-crafted controller. The Truth rows are diagnostics given the ground truth, and SawyerTruth shares one deterministic run. They are kept separate from deployable methods.','',
        'BC was trained on 225,000 pairs of attempted goals and executed commands. Adapt additionally collected 45,000 of its own histories from the same 2k-update intermediate model and then mixed them half and half with the original data. Both total 4k updates × 64. Each controller is shared by Point·Gaussian·FM. The estimators freeze E89 Full and reread the new history every episode. Since the history distribution also changes, the primary contrast is a system effect.','',*table,'',
        'In W&B, select config.experiment_id=E91, job_type=eval and plot cumulative_return, mean_success on ID/episode and OOD/episode per config.method. The diagnostic axes 0~3 are, in order, all first-episode samples, approach, descent, and push. The diagnostic is the action sensitivity with the observations of the 5 untrained E61 tasks fixed.']
    report(ID,lines,verdict,paths,runs)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='status':
        status()
    elif sys.argv[1]=='build':
        build()
    elif sys.argv[1]=='upload':
        upload()
