"""One comparable method, seed and job type per run. Pure local data export."""
import csv
from collections import defaultdict
import json
import hashlib
from statistics import fmean

from evidence import REPORT, ROOT, METHODS, SPLITS, require

PROJECT_URL = 'http://127.0.0.1:8080/sukchul/icrl-bench'
TOPIC = {
    'E01': ('Teacher Input', 'Teacher and latent input', 'Estimated', 'Effect of the code given to a frozen policy'),
    'E02': ('Robustness Training','Residual during training','Shuffled Residual','Difference between estimation-error correction and residual shuffling'),
    'E03': ('Baselines','History policy','SCARED','Reference comparison of two baseline policies with different training budgets'),
    'E04': ('Teacher Transfer','Teacher','Student Raw','Is Teacher information transferred to the Student at the same total budget'),
    'E05': ('Posterior Estimator','Estimator','Gaussian','Effect of swapping the estimator on a frozen goal Teacher'),
    'E06': ('Initial Noise','Initial sampling','Blind Goal','Effect of projection and randomization scheme on risk in the first episode'),
    'E07': ('Matched History','Estimator','Gaussian','Comparison of distribution score and first-action error on the same history'),
    'E08': ('Mixture Diagnosis','Mixture components','GMM1','Comparison of component count and selection effect on identical history'),
}
ES = dict.fromkeys(('E01','E02','E03'),2026121901)
ES.update(E04=2026121801,E05=2026121911,E06=2026121921,E07=2026121911,E08=2026121911)
ARMS = dict(exact='Clean Training',gaussian='Gaussian Noise',shuffle='Shuffled Residual',matched='Matched Residual')
EST = dict(gaussian='Gaussian',gmm1='GMM1',gmm4='GMM4',fm='FM')
LATENT = dict(fixed='Blind Fixed',resample='Blind Resample',sample='Estimated',oracle='Oracle',
              nearest_true='Nearest True',project='Projected',replay='Replay',project_same_history='Same History Projection')
NOISE = dict(tape='Fixed Noise',iid='IID Noise',tape_project='Fixed Noise Projected',iid_project='IID Noise Projected',blind='Blind Goal')
METRICS = dict(R='return', C='cost', V_pct='violation', R_sum='cumulative_return',
               C_sum='cumulative_cost', C_avg='mean_cost', V_prefix_pct='cumulative_violation')


def spec(eid,key,method,seed,job,teacher='none',estimator='none',suite=None,**extras):
    title,variable,baseline,purpose=TOPIC[eid]
    k=1 if eid=='E06' else 20
    tags=['darkpoint','icrl-comparison',eid.lower(),job]
    if eid in ('E05','E07','E08'):
        tags.append('posterior')
        if estimator=='FM':tags.append('flow-matching')
        for a,b in [('FM','Gaussian'),('FM','GMM4'),('GMM4','GMM1')]:
            if estimator in (a,b):tags.append(f'compare-{a}-{b}'.lower())
    if eid=='E04':tags.append('teacher-transfer')
    if eid in ('E07','E08'):tags.append('post-hoc')
    if eid=='E05' and key=='fm':extras.update(nfe=16,integrator='Euler')
    suite=suite or ('DP-FrozenGoal-1217' if eid=='E05' else f'DP-{eid}-{ES[eid]}')
    budget={'E02':'up to 300k additional transitions','E03':'30M SCARED or 27000600 history',
            'E04':'30M total including teacher and archive','E05':'8014774 replay presentations'}
    cfg=dict(experiment_id=eid, research_topic=title,environment='DarkPoint',method=method,
             teacher=teacher, estimator=estimator,seed=seed,comparison_suite=suite,
             comparison_variable=variable,baseline=baseline,eval_seed=ES[eid],episodes=k,horizon=75,
             tasks=256,history_retained=k>1,training_budget=budget.get(eid,'frozen, zero updates'),
             evaluation_protocol=f'K{k}-H75-per-episode-budget-ID-OOD',violation_unit='percent',
             attempt=2 if seed==44 and eid=='E05' else 1,job=job,**extras)
    if extras.get("training_role")=="reference":cfg.update(training_budget=str(extras["total_transitions"]),baseline="SCARED",comparison_variable="Reference policy")
    if eid=="E05":cfg.update(updates=813,presentations=8014774)
    if eid=='E06':cfg.update(draws=4,environment_K=20)
    if eid in ('E07','E08'):cfg.update(draws=64,source_weighting='equal four E05 sources',new_transitions=0)
    uid=f'dp1217{eid.lower()}{job}{key.replace("_","")}{seed}'
    return dict(id=uid,group=f'{eid} · {title}',name=f'{eid} · {method} · s{seed}',job_type=job,
                tags=tags,config=cfg,notes=purpose)


def describe(label,seed):
    tag,key=label.split('.')
    if tag=='inference':
        return spec('E05',key,EST[key],seed,'eval','Goal',EST[key],hold='episode')
    if tag in ('goal','raw'):
        diag=key in ('replay','project_same_history','nearest_true')
        return spec('E01',tag+key,f'{tag.title()} Teacher · {LATENT[key]}',seed,
                    'diagnostic' if diag else 'eval',tag.title(),'Gaussian' if key in ('sample','replay','project','project_same_history') else 'none',
                    input_mode=LATENT[key])
    if tag=='first':
        return spec('E06',key,NOISE[key],seed,'eval','Goal','Gaussian' if key!='blind' else 'none')
    if tag=='adapt':
        arm,inp=key.split('_')
        return spec('E02',key,ARMS[arm]+(' · Oracle' if inp=='oracle' else ''),seed,'eval','Goal',
                    'Gaussian' if inp=='estimated' else 'none',suite=f'DP-E02-{inp}-1901',input_mode=inp)
    if tag in ('baseline','reference'):
        return spec('E03' if tag=='baseline' else 'E04',key,'SCARED' if key=='scared' else 'History Only',seed,
                    'eval',suite='DP-E04-refs-1801' if tag=='reference' else None,
                    total_transitions=30000000 if key=='scared' else 27000600,
                    training_role='reference')
    if tag in ('student_goal','student_raw'):
        t=tag.split('_')[1].title()
        return spec('E04',tag+key,f'Student {t}'+(' · Episode' if key=='episode' else ''),seed,
                    'eval',t,'Gaussian',suite='DP-E04-'+key+'-1801',hold=key,utd=64,total_transitions=30000000)
    raise KeyError(label)


def read(name):
    with (REPORT/name).open() as f:
        yield from csv.DictReader(f)


def episodes():
    rows=defaultdict(lambda:defaultdict(list))
    for r in read('episodes.csv'):
        rows[r['method'],int(r['seed'])][r['split']].append(r)
    for (label,seed),splits in rows.items():
        run=describe(label,seed)
        cfg=run['config']
        if set(splits)!=set(SPLITS):
            require(label.startswith('student_'),label)
            continue
        series=[]
        for k in range(1,cfg['episodes']+1):
            point={}
            for sp,vals in splits.items():
                require(len(vals)==cfg['episodes'] and int(vals[k-1]['k'])==k and
                        int(vals[k-1]['eval_seed'])==cfg['eval_seed'],label)
                point[sp+'/episode']=k
                point.update({sp+'/'+v:float(vals[k-1][u]) for u,v in METRICS.items()})
            series.append(point)
        yield run,series


def training():
    groups=defaultdict(list)
    for r in read('learning.csv'):
        groups[int(r['seed']),r['method']].append(
            {'train/'+k:float(v) for k,v in r.items() if k not in ('seed','method') and v})
    for (seed,arm),rows in groups.items():
        yield spec('E05',arm,EST[arm],seed,'train','Goal',EST[arm]),rows
    for seed in range(42,45):
        folder=ROOT/'out'/f'adapt_{seed}'
        train=json.loads((folder/'trained.json').read_text())
        data=json.loads((folder/'trace.json').read_text())
        for arm in train['arms']:
            rows=[]
            for point in data:
                row={'train/round':point['train/round']}
                for key,v in point.items():
                    if key.startswith(arm+'/'):
                        var=key.split('/')[1]
                        field=dict(R='return',C='cost',V_pct='violation',steps='transitions').get(var,var)
                        row['train/'+field]=v
                rows.append(row)
            yield spec('E02',arm,ARMS[arm],seed,'train','Goal'),rows


def diagnostic():
    keys=('energy','sample_mse','corrected_mean_mse','variance','coverage90','width90','clip_rate','action_mse')
    cells=defaultdict(list)
    for r in read('cross.csv'):
        cells[int(r['seed']),r['estimator'],r['split'],int(r['k'])].append(r)
    mix=defaultdict(list)
    for r in read('mixture.csv'):
        if r['component']=='0':
            mix[int(r['seed']),r['split'],int(r['k'])].append(r)
    for eid,arms in [('E07',METHODS),('E08',('gmm1','gmm4'))]:
        for arm in arms:
            for seed in range(42,47):
                points=[]
                for k in range(1,21):
                    row={}
                    for sp in SPLITS:
                        cell=cells[seed,arm,sp,k]
                        require(len(cell)==4 and set(r['source'] for r in cell)==set(METHODS),'sources')
                        row[sp+'/episode']=k
                        row.update({sp+'/'+key:fmean(float(r[key]) for r in cell) for key in keys})
                        if eid=='E08' and arm=='gmm4':
                            for key in ('responsible_mass','max_weight','effective_components','best_mse','top_mse'):
                                row[sp+'/'+key]=fmean(float(r[key]) for r in mix[seed,sp,k])
                    points.append(row)
                yield spec(eid,arm,EST[arm],seed,'diagnostic','Goal',EST[arm]),points


def all_runs():
    seen=set()
    for factory in (episodes,training,diagnostic):
        for run,points in factory():
            require(run['id'] not in seen and points,run['id'])
            seen.add(run['id'])
            digest=hashlib.sha256(json.dumps(points,sort_keys=True,allow_nan=False).encode()).hexdigest()
            run['config']['data_sha256']=digest
            yield run,points
