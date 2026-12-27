"""Offline checks on all paired cells. Never count seed pairs or episodes as worlds."""
from fixed_trial import *
from results import curves
from commit_report import metrics
from shape_publish import package,report
from length_finish import publish,pending
from itertools import combinations,product
import traceback
def validate(i,c,m):
    data={};devices=set()
    n,k,h=(c[a] for a in ('trials_per_split','K','H'))
    for sp in SPLITS:
        with np.load(out(i)/(sp+'.npz')) as f:world=f['world'];budget=f['budget'] if 'budget' in f else None
        for s in c['seeds']:
            for t in [s]+[x for x in c['seeds'] if x!=s]:
                with np.load(path(i,m,s,t,sp)) as f:x=dict(f)
                assert (x['protocol'],x['split'],x['method'],x['seed'],x['recipient'],x['eval_seed'])==(c['protocol'],sp,m,s,t,c['eval_seed'])
                devices.add(str(x['uuid']))
                np.testing.assert_array_equal(x['world'],world)
                assert x['actions'].shape[:2]==(n,h) and np.isfinite(x['actions']).all()
                assert x['stamp'].shape==(n,) and all(len(z)==64 for z in x['stamp'])
                if t==s:ref=x
                for a in ('actions','stamp'):np.testing.assert_array_equal(x[a],ref[a])
                fields=['reward','success','length']
                if budget is not None:
                    fields.append('cost')
                    np.testing.assert_array_equal(x['budget'],budget)
                    assert np.isfinite(budget).all() and (x['cost']>=0).all()
                for a in fields:
                    assert x[a].shape==(n,k) and np.isfinite(x[a]).all()
                    np.testing.assert_array_equal(x[a][:,0],ref[a][:,0])
                assert np.isin(x['success'],[0,1]).all() and ((x['length']>=1)&(x['length']<=h)).all()
                if i in (242,244,245,246):np.testing.assert_array_equal(x['success'],x['reward'])
                data[s,t,sp]=metrics(x)
    assert len(devices)==1
    return data
def aggregate(data,sp,same):
    rows=[v for (s,t,b),v in data.items() if (s==t)==same and sp==b]
    assert len(rows)==(3 if same else 6)
    return {a:np.mean([v[a] for v in rows],axis=0) for a in rows[0]}
def inference(data,sp,ss):
    per=[];sub=[[],[]]
    for s,t in combinations(ss,2):
        both=[]
        for a,b in ((s,t),(t,s)):
            same=data[a,a,sp]['success']
            v=same[:,1]-data[a,b,sp]['success'][:,1]
            both.append(v)
            for hit in range(2):sub[hit].extend(v[(same[:,0]>0)==hit])
        per.append(np.mean(both,axis=0))
    d=np.mean(per,axis=0)
    rng=np.random.default_rng(202612242)
    boot=np.concatenate([d[rng.integers(len(d),size=(200,len(d)))].mean(1) for _ in range(50)])
    return dict(delta=float(d.mean()),bounds=np.percentile(boot,[.3125,99.6875]).tolist(),
                pair=np.mean(per,axis=1).tolist(),conditional=[(len(x),float(np.mean(x)) if len(x) else None) for x in sub])
def decide(stats,safe):
    x=stats['OOD']
    if x['bounds'][1]<5:return 'claim of an effect of 5%p or more stopped'
    if safe and x['delta']>=5 and x['bounds'][0]>0 and min(x['pair'])>0 and stats['ID']['delta']>=-5:return 'checkpoint-dependent support candidate'
    return 'on hold'
def tri(a,j=-1):
    def val(u):return f'{a[u][j]:.3f}' if u in a else '—'
    return ' / '.join(map(val,['cumulative_return','mean_cost','cumulative_violation']))
def diff(a,b):return {k:a[k]-b[k] for k in a}
def run(i,public):
    c=guard(i);d=out(i);e=f'E{i}';ss=c['seeds'];k=c['K']
    title=c['comparison_suite']
    expert={242:'[training-only ground-truth reference] [heuristic] Map-based shortest-path expert.',
            243:'[training-only ground-truth reference] [heuristic] Planning expert following rules and inventory. [heuristic] Valid-slot mask of stones and potions public at inference. [heuristic] Evaluation success is a +15 submission.',
            244:'[training-only ground-truth reference] [heuristic] Direction-control expert using the corridor and goal position.',
            247:'[training-only ground-truth reference] A PPO Teacher with access to the hidden rule was trained before the current split.'}.get(i,
            '[training-only ground-truth reference] [heuristic] PD expert that knows the goal order.' if i>=248 else '[training-only ground-truth reference] Teacher that knows the goal and hazard positions.')
    expert+=' [heuristic] The initial ASTEROID collection is expert demonstration.'
    data={m:validate(i,c,m) for m in ARMS}
    paths=[path(i,m,*q) for m in ARMS for q in pairs(c)]
    assert len(set(paths))==len(paths)==c['expected']
    stats={m:{b:inference(data[m],b,ss) for b in SPLITS} for m in ARMS}
    avg={(m,b,z):curves(aggregate(data[m],b,z)) for m,b,z in product(ARMS,SPLITS,[True,False])}
    safe=True
    for b in SPLITS:
        a=diff(avg['ASTEROID',b,True],avg['ASTEROID',b,False])
        if 'cost' in a:safe &= bool(a['mean_cost'][-1]/c['H']<=.01 and a['cumulative_violation'][-1]<=1)
    x=stats['ASTEROID']['OOD'];ver=decide(stats['ASTEROID'],safe)
    verdict=f"ASTEROID {ver} · OOD episode-2 success rate keep−swap {x['delta']:+.2f}%p [{x['bounds'][0]:+.2f}, {x['bounds'][1]:+.2f}]"
    entries=[]
    for m,s,t in product(ARMS,ss,ss):
        rows=[dict(episode=j+1) for j in range(k)]
        for sp in SPLITS:
            for j,row in enumerate(rows):row[sp+'/episode']=j+1
            for key,vals in curves(data[m][s,t,sp]).items():
                for row,v in zip(rows,vals):row[sp+'/'+key]=float(v)
        meta,_=package(e,title,'ASTEROID',m+'To'+str(t),s,rows,recipient_seed=t,environment=title.split()[0],eval_seed=c['eval_seed'],
              K=k,H=c['H'],trials_per_split=c['trials_per_split'],heuristic=RULE,expert=expert,retained_history=True,
              evaluation_protocol=PLAN.name,protocol_sha=c['protocol'],source_experiment='E'+str(model(i,m)))
        meta['job_type']='eval';meta['tags']+=c['tags']
        meta['config'].update(comparison_suite=title,comparison_variable=c['comparison_variable'],training_budget=c['training_budget'])
        entries.append((meta,rows))
    info=[f'# {e} · {title}','',verdict,'',
        f"Training {ss} · action evaluation {c['eval_seed']} + batch start index · {c['trials_per_split']} tasks each for ID/OOD · K{k} H{c['H']} · full history kept across episodes · existing evaluation worlds · {c['gpu']} · labels and additional training 0.",
        RULE,expert,'[ground-truth reference] Success is used only as an evaluation metric. Agreement of episode-1 actions, public tokens and observed outcomes was verified.',
        ('The budget is restored every episode. Relative safety criterion on both splits '+('met' if safe else 'not met')) if i in (244,245,246) else 'An environment without cost or violation criteria. — means undefined.',
        f'[All episodes and per-seed results]({e}/episodes.md) · [Paired comparison]({e}/contrasts.md) · [Verification]({e}/check.json)',
        'In W&B eval, check cumulative_return, mean_cost, cumulative_violation, success per episode for ID or OOD.','']
    ep=['# All-episode results',RULE,expert,'Violation is the episode fraction (%), — means undefined.']
    detail=['# Balanced swap contrasts',RULE,expert,'Seed-pair order '+str(list(combinations(ss,2)))+' · keep−swap, in %p. The per-condition sample count has the same task duplicated across several directions.']
    for sp in SPLITS:
        info+=['## '+sp,'','|Method|Cumulative Return / mean Cost / episode violation rate (%)|Episode-2 success rate (%)|','|---|---|---|']
        detail+=['## '+sp]
        for m in ARMS:
            y=stats[m][sp]
            detail+=[m+' · episode-2 difference %.3f · interval %s · seed pairs %s · by first-episode failure/success (count per direction, difference) %s'%(y['delta'],y['bounds'],y['pair'],y['conditional'])]
            for same in [True,False]:
                a=avg[m,sp,same]
                label=m+(' keep' if same else ' swap [mixed · includes heuristic]')
                info+=[f"|{label}|{tri(a)}|{a['success'][1]:.2f}|"]
                for control in ARMS[:2]:
                    if control!=m:detail+=[f'{label} − {control} same condition · cumulative Return / mean Cost / episode violation rate difference '+tri(diff(a,avg[control,sp,same]))]
            v=diff(avg[m,sp,True],avg[m,sp,False])
            detail+=[f'{m} keep−swap · cumulative Return / mean Cost / episode violation rate difference '+tri(v)]
            for tag,a in [('keep',avg[m,sp,True]),('swap',avg[m,sp,False])]+[(f'{s}→{t}',curves(data[m][s,t,sp])) for s,t in product(ss,ss)]:
                ep+=['',f'## {sp} {m} {tag}','','|k|Return|Cost|Violation rate (%)|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate (%)|Success rate (%)|','|---|---|---|---|---|---|---|---|---|']
                for j in range(k):
                    ep.append('|'+str(j+1)+'|'+'|'.join(f'{a[b][j]:.4f}' if b in a else '—' for b in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success'))+'|')
        info+=['']
    info+=['The 99.375% interval is a world-level resampling conditional on 3 fixed models. It does not guarantee independent training reproduction or generalization across task families. Path and model fit and the use of memory cannot be separated.']
    if not public:return verdict
    for fn,lines in [('episodes',ep),('contrasts',detail)]: (d/(fn+'.md')).write_text('\n'.join(lines)+'\n')
    write(d/'stats.json',stats=stats,verdict=verdict,safe=safe)
    (d/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    report(e,info,verdict,paths,lambda:entries)
    try:publish([a for a in entries if pending(a)])
    except Exception:traceback.print_exc()
    from finalize import finalize
    finalize(e,e)
if __name__=='__main__':run(int(sys.argv[1]),True)
