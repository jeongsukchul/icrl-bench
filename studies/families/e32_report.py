"""Aggregate E32 by task first. Paired resampling across tasks and encoder seeds."""
import csv
import hashlib
import json
import sys
import numpy as np
from common import ROOT,REPO,note,write
from results import csvout,rid,LINK
from e32_queries import ES,SIGNALS,LAGS,category,inside
D=ROOT/'reports/E32'
SEEDS=(42,43,44)
METHODS={'G':'Gaussian','F':'FM'}
ARCHIVE=REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def masks(signal,q,xy,frames,first):
    out={s:category(q,s) for s in LAGS}
    if signal=='hazard':
        gap=np.linalg.norm(xy[:,0]-xy[:,1],axis=-1)
        out['near_pair']=out['five_plus']&(gap<=.40)
        old=np.zeros(len(q),bool)
        for ix in np.where(out['five_plus'])[0]:
            i,k=q[ix,:2]
            recent=frames[i,first[i,k-4]+1:first[i,k]+1,30:32]*1.5
            old[ix]=(np.square(recent-xy[ix,0]).sum(1)>.4**2).all()
        out['no_revisit']=old
    for k in range(20):out[f'k{k+1}']=q[:,1]==k
    return out

def collect():
    data={}
    checks={}
    for seed in SEEDS:
        path=ROOT/f'raw/E32-{seed}.npz'
        checks[path.name]=sha(path)
        with np.load(path) as p:data[seed]=dict(p)
        assert int(data[seed]['seed'])==seed
        for tag,method in METHODS.items():
            f=ROOT/f'models/E30-{seed}/models/{method.lower()}/model.msgpack'
            assert sha(f)==str(data[seed][tag+'_sha'])
    top=data[42]
    labels=list(top['metrics'])
    test=top['test']
    np.testing.assert_array_equal(test,json.loads((ROOT.parent/'transfer_interventions_1217/estimator/inputs/split.json').read_text())['test'])
    assert len(set(test))==82
    with np.load(ARCHIVE) as a:
        frames=a['frames']
        start=np.nonzero(a['valid']&(frames[:,:,25]==0))[1].reshape(len(frames),20)
        layout=a['layout']
    rows=[];stats=[];intervals=[]
    for name in SIGNALS:
        q=top[name+'_q']
        xy=top[name+'_xy']
        i,k,j,p,n=q.T
        assert (np.isin(i,test)).all() and (k>j).all() and (np.maximum(p,n)<=start[i,k]-2).all()
        np.testing.assert_array_equal(xy,1.5*frames[i[:,None],q[:,3:],30:32])
        oracle=inside(layout[i,None],xy,name)
        assert oracle[:,0].all() and not oracle[:,1].any()
        # Directly checking membership in the stored positive point list is the memory ceiling.
        for t,ep,pt,no in q[:,[0,1,3,4]]:
            past=frames[t,1:start[t,ep]-1]
            mem=past[past[:,28 if name=='hazard' else 27]==(5 if name=='hazard' else 1),30:32]
            assert (mem==frames[t,pt,30:32]).all(1).any() and not (mem==frames[t,no,30:32]).all(1).any()
        for raw in data.values():
            for key in [name+'_q',name+'_xy','metrics','test']:np.testing.assert_array_equal(raw[key],top[key])
            for tag in METHODS:
                val=raw[tag+'_'+name]
                assert np.isfinite(val).all() and (val>=0).all() and (val<=1).all()
                np.testing.assert_allclose(val[10],(val[8]+val[9])/2)
                np.testing.assert_allclose(val[15],(val[13]+val[14])/2)
        for lag,mask in masks(name,q,xy,frames,start).items():
            if not mask.any():continue
            tasks,index,count=np.unique(i[mask],return_inverse=True,return_counts=True)
            for tag,method in METHODS.items():
                allvals=[]
                for seed in SEEDS:
                    val=data[seed][tag+'_'+name][:,mask]
                    arr=np.stack([np.bincount(index,weights=v)/count for v in val],1)*100
                    allvals.append(arr)
                    rows.append(dict(signal=name,lag=lag,method=method,seed=seed,tasks=len(tasks),
                                     pairs=int(mask.sum()),**dict(zip(labels,arr.mean(0)))))
                values=np.stack(allvals)
                meta=dict(signal=name,lag=lag,method=method,tasks=len(tasks),pairs=int(mask.sum()))
                stats.append(dict(**meta,**dict(zip(labels,values.mean((0,1))))))
                if lag.startswith('k'):continue
                def col(k):return values[:,:,labels.index(k)]
                extra={'joint_minus_xy':col('joint')-col('xy'),'joint_minus_e':col('joint')-col('e'),
                       'joint_minus_swap':col('joint')-col('both_swap'),'joint_minus_ranking':col('joint')-col('ranking'),
                       'ranking_minus_other':col('ranking')-col('other_ranking'),
                       'miss_minus_other':col('miss')-col('other_miss')}
                x=np.concatenate([values,np.stack(list(extra.values()),axis=-1)],-1)
                rng=np.random.default_rng(ES)
                sw=rng.multinomial(3,[1/3]*3,size=2000)/3
                tw=rng.multinomial(len(tasks),np.full(len(tasks),1/len(tasks)),size=2000)/len(tasks)
                means=np.einsum('rs,rt,stm->rm',sw,tw,x,optimize=True)
                ci=np.quantile(means,[.025,.975],axis=0)
                for label,v,l,h in zip(labels+list(extra),x.mean(1).T,*ci):
                    intervals.append(dict(**meta,metric=label,mean=v.mean(),lower=l,upper=h,s42=v[0],s43=v[1],s44=v[2]))
    csvout(D/'by_seed.csv',rows)
    csvout(D/'metrics.csv',stats)
    csvout(D/'intervals.csv',intervals)
    write(D/'checksums.json',**checks)
    for r in stats:
        if r['lag'] in ('five_plus','no_revisit','near_pair','all'):
            print(*[r[k] if isinstance(r[k],(int,str)) else round(r[k],2) for k in r])

if __name__=='__main__' and sys.argv[1]=='check':collect()

def read_csv(name):
    with (D/name).open() as f:return list(csv.DictReader(f))

def jobs32():
    data=read_csv('by_seed.csv')
    for method in METHODS.values():
        for seed in SEEDS:
            logs=[dict(episode=k) for k in range(1,21)]
            for r in data:
                if r['method']!=method or int(r['seed'])!=seed or not r['lag'].startswith('k'): continue
                out=logs[int(r['lag'][1:])-1]
                for field,v in r.items():
                    if field not in ('signal','method','seed','lag'):
                        key=field if field in ('pairs','tasks') else field+'_pct'
                        out[r['signal']+'/'+key]=float(v)
            for row in logs:
                for signal in SIGNALS:
                    for n in ('tasks','pairs'):row.setdefault(signal+'/'+n,0)
            config=dict(experiment_id='E32',comparison_suite='family-1218-E32',comparison_variable='method',
                        baseline='Gaussian',method=method,task='DarkPoint',seed=seed,eval_seed=ES,
                        retained_history=True,K=20,H=75,attempt=1,trials=82,cohort='reused held-out histories',
                        training_budget='frozen encoders, readouts only 1200 minibatches, zero env steps',
                        maps_per_history=128,units='percent',data_sha256=hashlib.sha256(json.dumps(logs,sort_keys=True).encode()).hexdigest())
            meta=dict(id=rid('E32',method,seed),name=f'E32 · {method} · s{seed}',job_type='diagnostic',
                      group='E32 · DarkPoint observed memory',config=config,
                      tags=['family-1218','observed-memory','icrl-comparison','E32',method])
            yield meta,logs

def upload():
    import publish as wb
    wb.ROOT=ROOT
    wb.DEST=ROOT/'reports/wandb'
    client=wb.connect()
    client[0].require('core')
    for meta,rows in jobs32():wb.publish(client,meta,rows)

if __name__=='__main__' and sys.argv[1]=='upload':upload()

def judgement(r):
    if int(r['tasks'])<30:return 'insufficient tasks'
    val=lambda k: float(r[k])
    if val('miss')<20:return 'positive-miss improvement on hold'
    if val('joint')>=80 and val('joint')-max(val('xy'),val('both_swap'))>=5:
        return 'review output consistency B'
    if val('joint')<80 and val('e')<80:return 'review memory A'
    return 'A·B on hold, control criteria not met'

def report():
    data=read_csv('metrics.csv')
    by={(r['signal'],r['lag'],r['method']):r for r in data}
    def get(signal,lag,m):return by[signal,lag,m]
    def tab(r,fields):
        return '|'.join(f"{float(r[k]):.2f}" for k in fields.split())
    main=[get('hazard','five_plus',m) for m in METHODS.values()]
    status=list(map(judgement,main))
    verdict=status[0] if status[0]==status[1] else 'on hold due to conflict between estimators'
    intro=[f'# E32 · Memory of observed positions and generated maps · {verdict}','',
           'An offline diagnostic. The existing Gaussian and FM of training seeds 42·43·44 were fixed. The stored E05 histories were split, as in E31, into 648 training, 82 validation and 82 evaluation. Diagnostic random seed 2026122432, K=20, H=75, history kept across episodes. Only the readout was fit; there are no new rollouts and no OOD, Return, Cost or budget violation rate measurements.','',
           '[Registered criteria](../../../../research/protocols/20261218_observed_memory.md) · [All-episode table](E32/episodes.md) · [Results by seed](E32/by_seed.csv) · [All metrics](E32/metrics.csv) · [Contrasts and intervals](E32/intervals.csv) · [Check](E32/check.json)','',
           '## Verdict by pre-registered criteria','',
           'For positive·negative pairs from the same episode at least 5 episodes back, we measured the fraction in which the positive of the two positions was scored higher. A tie is 0.5 points. After averaging per task, tasks and the three seeds were weighted equally. The unit is % and differences are %p. The main comparison is hazard zones.','']
    for r,label in zip(main,status):
        intro+= [f"- {r['method']} · {label}. Combined history-and-summary score {float(r['joint']):.2f}%, vs position alone {float(r['joint'])-float(r['xy']):+.2f}%p, vs other-task swap {float(r['joint'])-float(r['both_swap']):+.2f}%p."]
    intro+=['','The combined history-and-summary score is at least 80% but did not exceed position alone and the other-task swap by 5%p each. So the high score is hard to use as evidence of task-specific memory. Non-detection does not prove forgetting either.','',
            '## A · History readout','',
            'The position-only readout was given the same spatial basis. e is the existing 8-dimensional evidence and h is the 64-dimensional output of the Transformer. Swap inserts the representation of a different task from the same episode. The last column was swapped from training onward. Looking up directly in the raw records that store per-position reward·cost gives 100%.','',
            '|5+ episodes back|Model|Tasks / pairs|Position|Position+e|Position+h|Position+h+e|h swap|e swap|Both swap|Swap from training|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for signal,title in zip(SIGNALS,['Hazard','Goal']):
        for m in METHODS.values():
            r=get(signal,'five_plus',m)
            intro.append(f"|{title}|{m}|{r['tasks']} / {r['pairs']}|{tab(r,'xy e h joint h_swap e_swap both_swap train_swap')}|")
    intro+=['','## B · Consistency of generated maps at the same position','',
            '128 maps were generated at each episode start. In each map, a positive position outside the corresponding region is a miss and a negative position inside is a false alarm. Ranking compares the two positions by the fraction of the 128 maps containing each. Joint satisfaction is the fraction where one sample gets both conditions right. Other task is the generated map of a different task at the same time point.','',
            '|5+ episodes back|Model|Miss|False alarm|Joint satisfaction|Ranking|Other-task miss|Other-task false alarm|Other-task ranking|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for signal,title in zip(SIGNALS,['Hazard','Goal']):
        for m in METHODS.values():
            intro.append(f"|{title}|{m}|{tab(get(signal,'five_plus',m),'miss false_alarm both_correct ranking other_miss other_false_alarm other_ranking')}|")
    intro+=['','## Uncertainty of the hazard position contrasts','',
            'An exploratory 95% interval from cross-resampling seeds and test tasks. The number of pairs and the number of map samples were not used as independent replicate counts.','',
            '|Difference %p|Model|Mean [95%]|s42|s43|s44|','|---|---|---:|---:|---:|---:|']
    aliases={'joint_minus_xy':'h+e − position','joint_minus_e':'h+e − e','joint_minus_swap':'h+e − both swap',
             'ranking_minus_other':'map ranking − other task','miss_minus_other':'miss − other task'}
    for r in read_csv('intervals.csv'):
        if r['signal']=='hazard' and r['lag']=='five_plus' and r['metric'] in aliases:
            intro.append(f"|{aliases[r['metric']]}|{r['method']}|{float(r['mean']):+.2f} [{float(r['lower']):+.2f}, {float(r['upper']):+.2f}]|{tab(r,'s42 s43 s44')}|")
    def table(groups):
        lines=['|Signal|Time point|Model|Tasks / pairs|Position|Position+e|Position+h|Position+h+e|Map miss|False alarm|Ranking|Other-task ranking|',
               '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for signal,title in zip(SIGNALS,('Hazard','Goal')):
            for lag,name in groups:
                if signal=='goal' and lag in ('near_pair','no_revisit'):continue
                for m in METHODS.values():
                    r=by.get((signal,lag,m))
                    value=f"{r['tasks']} / {r['pairs']}|"+tab(r,'xy e h joint miss false_alarm ranking other_ranking') if r else '0 / 0|'+'—|'*7+'—'
                    lines.append(f"|{title}|{name}|{m}|{value}|")
        return lines
    intro+=['','## Delay and position bias','',
            'Delay is the number of episodes elapsed since the queried episode. 5+ not revisited means the public positions of the last 4 episodes did not come within 0.4m of the positive position. Revisits in intermediate physics states cannot be excluded. 5+ near means the positive and negative are at most 0.4m apart. The goal position is fixed, so the delay cannot be interpreted as memory time since the last discovery.','']
    intro+=table([('one','1'),('two_four','2–4'),('five_plus','5+'),('near_pair','5+ near'),('no_revisit','5+ not revisited')])
    intro+=['','## Data and limitations','',
            'Cost is added at most five times per action. Position supervision used only costs 5 and 0, and the goal used rewards 1 and 0. The two most recent feedbacks were excluded. One pair was drawn only from episodes containing both positive and negative positions. This does not mean the collision rate during rollouts. The histories are not data obtained by re-running the frozen policy, so distribution shift and actual behavior improvement are unverified. Limits of the readout, the position distribution, and input changes caused by task swaps remain. [Design review](../checks/E32-design.md).','',
            '## Local W&B','',f'In the [project]({LINK}), select experiment_id=E32, comparison_suite=family-1218-E32, job_type=diagnostic and group by method. Put episode on the horizontal axis and compare hazard/joint_pct, hazard/xy_pct, hazard/miss_pct, hazard/ranking_pct, hazard/other_ranking_pct and the same goal metrics.','']
    for m in METHODS.values():
        intro.append(m+' · '+' · '.join(f'[s{s}]({LINK}/runs/{rid("E32",m,s)})' for s in SEEDS))
    (D/'draft.md').write_text('\n'.join(intro)+'\n')
    (D/'episodes.md').write_text('\n'.join(['# E32 · Diagnostics of past positions up to the start of each episode','',
        'All valid pairs that appeared before reaching the episode were averaged per task. The unit is %. A dash means no valid pairs. [Verdict](../E32.md)','']+
        table([(f'k{i}',str(i)) for i in range(1,21)]))+'\n')
    write(D/'check.json',verdict=verdict,sha256=json.loads((D/'checksums.json').read_text()),runs=6,
          splits=[648,82,82],seed_checks=list(SEEDS),diagnostic_seed=ES,steps=0)
if __name__=='__main__' and sys.argv[1]=='report':report()
