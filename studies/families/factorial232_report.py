"""Validate training data parity, paired decomposition and publish E232 once."""
from factorial232 import *
import fcntl
import json
import subprocess
import traceback
from matched_report import table,line
from shape_publish import package,report
from commit_report import metrics
from results import curves
from length_finish import pending,publish

def name(m):return m+' [heuristic]' if m in ('Null','NullAux','Zero') else m

def job(s,m,kind,rows):
    c=guard()
    tag='Fit'+m if kind=='train' else m
    meta,_=package('E232',LABEL,c['baseline'],tag,s,rows,environment=c['task'],eval_seed=c['eval_seed'],
        trials_per_split=128,K=10,H=20,retained_history=True,protocol_sha=c['protocol'],evaluation_protocol=PROTOCOL.name,
        labels=12800,batch_size=64,assignment=c['sources'][str(s)]['ordered'] if m not in ('DPT','ASTEROID') else 'reference',
        heuristic='zero during training and evaluation' if m in ('Null','NullAux') else 'zero during evaluation' if m=='Zero' else 'no z override')
    meta['name']=f'E232 · {m} · s{s}'
    meta['job_type']=kind
    meta['config'].update(method=m,**{k:c[k] for k in ('comparison_suite','comparison_variable','updates','training_budget')})
    if m in REF:meta['config'].update(updates=0,training_budget='reused',source_experiment='E231' if m=='Zero' else 'E209')
    meta['tags']+=c['tags']
    return meta,rows

def collect(s,m):
    c=guard()
    data={}
    rows=[{'episode':t+1} for t in range(10)]
    for sp in SPLITS:
        with np.load(raw(I,s,m,sp)) as f:d=dict(f)
        assert d['method']==m and d['seed']==s and d['split']==sp and d['eval_seed']==c['eval_seed']
        assert d['protocol']==c['protocol'] and d['action'].shape==(128,10,20) and (d['length']==20).all()
        assert (d['submissions']<=3).all() and (d['potions']<=12).all() and np.isfinite(d['reward']).all()
        np.testing.assert_array_equal(d['success'],(d['step_reward']==15).any(2))
        np.testing.assert_array_equal(d['reward'],d['step_reward'].sum(2))
        ref=control(m if m in REF else 'FM',s,sp)
        for k in ('world','source','stones','pots','action','step_reward','reward','success','length') if m in REF else ('world','source','stones','pots'):
            np.testing.assert_array_equal(d[k],ref[k])
        data[sp]=metrics(d)
        for key,v in curves(data[sp]).items():
            for t,val in enumerate(v):rows[t][sp+'/'+key]=float(val)
        for t,row in enumerate(rows):row[sp+'/episode']=t+1
    jobs=[job(s,m,'eval',rows)]
    if m in FIT:
        folder=modeldir(I,s)
        cov=read(folder/(m+'.coverage'))
        assert cov['assignment']==proof(s)['ordered'] and cov['labels']==12800
        meta=read(folder/(m+'.json'))
        assert meta['protocol']==c['protocol'] and meta['sha']==digest(folder/(m+'.msgpack'))
        assert len(meta['rows'])==10
        for t,row in enumerate(meta['rows']):
            assert row['train/updates']==400*(t+1) and row['train/labels']==12800
            assert (row['train/context_loss']>0)==(m!='Null')
        jobs.append(job(s,m,'train',meta['rows']))
    return jobs,data

def build():
    cfg=guard()
    jobs=[];data={};files=[]
    for s in SEEDS:
        assert proof(s)==cfg['sources'][str(s)]
        for m in ALL:
            records,d=collect(s,m)
            jobs+=records
            for sp in SPLITS:
                files.append(raw(I,s,m,sp))
                data[sp,s,m]=d[sp]
    assert len(set(files))==66 and len(jobs)==42
    idx=np.random.default_rng(cfg['eval_seed']).integers(128,size=(4000,128))
    summary=table('Split|Method|Cumulative Return|Mean Cost|Episode violation rate|Episode success %|Discovered %')
    episodes=table('Split|Method|Episode|Return|Cost|Episode violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation rate|Success %|Discovered %')
    seeds=table('Split|Method|Seed|Cumulative Return|Mean Cost|Violation rate|Episode success %')
    pairs=table('Split|Contrast|Δ cumulative Return|Task 95% interval|Per-seed Δ|Δ Cost|Δ violation rate')
    main=pairs[:]
    stats={}
    for sp in SPLITS:
        V={}
        for m in ALL:
            group=[data[sp,s,m] for s in SEEDS]
            v=curves({k:np.concatenate([d[k] for d in group]) for k in group[0]})
            V[m]=np.stack([d['return'].sum(1) for d in group])
            for s,d in zip(SEEDS,group):
                seeds.append(line(sp,name(m),s,d['return'].sum(1).mean(),'—','—',d['success'].mean()))
            summary.append(line(sp,name(m),V[m].mean(),'—','—',v['mean_success'][-1],v['discovered'][-1]))
            for t in range(10):
                episodes.append(line(sp,name(m),t+1,v['return'][t],'—','—',v['cumulative_return'][t],'—','—','—',v['success'][t],v['discovered'][t]))
        def compare(label,delta,key=False):
            lo,hi=np.quantile(delta.mean(0)[idx].mean(1),[.025,.975])
            per=delta.mean(1)
            stats[sp,label]=[delta.mean(),lo,hi,*per]
            row=line(sp,label,delta.mean(),f'[{lo:+.4f}, {hi:+.4f}]',', '.join(f'{v:+.4f}' for v in per),'—','—')
            pairs.append(row)
            if key:main.append(row)
        keys=[('FM','NullAux'),('FM','Zero'),('Zero','NullAux'),('NullAux','Null'),('Aux','Replay'),('Null','Replay'),('NullAux','Aux')]
        for a,b in dict.fromkeys(keys+list(product(ALL,ALL))):
            if a!=b:compare(name(a)+'−'+name(b),V[a]-V[b],(a,b) in keys)
        compare('[heuristic] (NullAux−Null)−(Aux−Replay)',V['NullAux']-V['Null']-V['Aux']+V['Replay'],True)
        np.testing.assert_array_equal(V['FM']-V['NullAux'],(V['FM']-V['Zero'])+(V['Zero']-V['NullAux']))
    key='FM−'+name('NullAux')
    v,l,h,*per=stats['ID',key]
    result='independent validation candidate' if v>=5 and l>0 and min(per)>0 and stats['OOD',key][0]>=-5 else 'expansion at this scale stopped' if h<5 else 'on hold'
    verdict=f'{result} · ID {key} {v:+.4f} [{l:+.4f}, {h:+.4f}] · criterion +5'
    for tag,rows in [('summary',summary),('contrasts',pairs),('episodes',episodes),('seeds',seeds)]:
        (D/(tag+'.md')).write_text('\n'.join(rows)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    params=', '.join(f"{name(m)} {read(modeldir(I if m in FIT else 209,52)/(m+'.coverage'))['parameters']:,}" for m in ('Replay','Aux','Null','NullAux','FM'))
    notes=['# E232 · Value of FM samples at training time in Alchemy','',verdict,'',
       'Training 52·53·54, evaluation 2026124209, 128 tasks each for ID and OOD. K10 H20, full public history kept across episodes. Cost and budget are not defined. This is an exploratory experiment designed after seeing E209.',
       '','DPT uses fixed histories and ASTEROID staged collection. The rest share the same 12,800 action labels and order. 4,000×64 updates. Aux adds only the FM auxiliary loss to Replay. The E209 baselines and E231 Zero were reused after verification.',
       '','[training-only ground-truth reference] A planning expert that knows the rules and inventory provides the actions. The FM loss supervises the actual rule. [heuristic] The expert demonstrated in the first stage of ASTEROID collection. [heuristic] A +15 submission was judged an episode success. Public slot validity is a common action constraint.',
       '','[mixed · includes heuristic] [heuristic] Null uses z=0 in training and evaluation and has no auxiliary loss. [heuristic] NullAux uses the same zero vector and the FM auxiliary loss. [heuristic] Zero trains FM and then inserts 0 only at evaluation. All keep the query attention.',
       '',f'The total parameter count is {params}. Weights multiplied by the zero vector cannot carry input-dependent information. The auxiliary loss also affects the shared representation and global gradient clipping.',
       '','4,000-draw intervals from paired resampling of per-task seed means. Seed uncertainty and multiple contrasts are not reflected. The verdict covers only ID FM−NullAux and does not establish small differences or equivalence.',
       '','[All episodes](E232/episodes.md) · [Per seed](E232/seeds.md) · [Paired comparison](E232/contrasts.md). In W&B, check cumulative_return and success per split with job_type=eval, grouped by config.method.','']
    report('E232',notes+summary+['']+main,verdict,files,lambda:jobs)
    return jobs

def watch():
    from finalize import finalize
    complete=set()
    while not (D.parent/'E232.md').exists():
        batch=[]
        for s,m in product(SEEDS,ALL):
            if (s,m) in complete or not all(raw(I,s,m,sp).exists() for sp in SPLITS):continue
            jobs,_=collect(s,m)
            complete.add((s,m))
            batch.extend(j for j in jobs if pending(j))
        if batch:
            try:publish(batch)
            except Exception:traceback.print_exc()
        if len(complete)<33:
            time.sleep(12)
            continue
        jobs=build()
        prompt='Review only. No commands. Critique the registered decision and alternatives in English.\n'+PROTOCOL.read_text()+(D/'draft.md').read_text()[:5200]
        try:
            r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=prompt,text=True,capture_output=True,timeout=80)
            (ROOT/'checks/E232-review.err').write_text(r.stderr+('' if not r.returncode else r.stdout))
            if not r.returncode:(ROOT/'checks/E232-review.md').write_text(r.stdout)
        except (OSError,subprocess.TimeoutExpired) as e:print(e)
        try:publish([j for j in jobs if pending(j)])
        except Exception:traceback.print_exc()
        finalize('E232','E232')

if __name__=='__main__':
    with (ROOT/'logs/E232-report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:watch();break
            except Exception:traceback.print_exc();time.sleep(45)
