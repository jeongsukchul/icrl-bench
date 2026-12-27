"""Paired-world audit, registered decision and local reports."""
from dynamics_study import *
from fixed_report import tri,metrics,curves,package,report,publish,pending
import json,traceback
def paired(x):
    per=x.sum(-1).mean(-1)
    d=x.sum(-1).mean(0)
    rng=np.random.default_rng(252)
    interval=np.percentile(d[rng.integers(len(d),size=(10000,len(d)))].mean(1),[1.25,98.75])
    return dict(mean=float(d.mean()),seeds=per.tolist(),bounds=interval.tolist())
def run(i,public=True):
    c=validate(i);d=out(i);e=f'E{i}';ss=c['seeds'];k=c['K'];old,src=FROM[i]
    title=c['comparison_suite']
    expert=('[training-only ground-truth reference] Task supervision and the goal·rule code of the pre-split PPO Teacher. Possible exposure to the existing Teacher.' if i==252 else
            '[training-only ground-truth reference] 69-dimensional rule supervision. [heuristic] Rule·inventory planning expert during training. [heuristic] Valid-slot mask based on public inventory at inference. [heuristic] Episode success is a +15 submission.')
    expert+=' [heuristic] ASTEROID initially uses expert demonstrations. [heuristic] Transition-model training data was collected with uniform actions.'
    def label(m):
        return m+(' [mixed · includes heuristic]' if i==253 or m in NEW else '')
    data={};paths=[];entries=[];models={};init={}
    def entry(method,s,rows,job):
        meta,_=package(e,title,'First',method,s,rows,environment=title.split()[0],eval_seed=c['eval_seed'],
                 K=k,H=c['H'],trials_per_split=128,heuristic=RULE,expert=expert,retained_history=True,
                 evaluation_protocol=PLAN.name,protocol_sha=c['protocol'],source_experiment='E'+str(src))
        meta['job_type']=job;meta['tags']+=c['tags']
        meta['config'].update(comparison_suite=title,comparison_variable=c['comparison_variable'],training_budget=c['training_budget'] if method.startswith(('Dynamics','Shuffle')) else 'frozen',updates=3000 if job=='train' else 0)
        entries.append((meta,rows))
    for m,s in itertools.product(c['methods'],ss):
        rows=[dict(episode=t+1) for t in range(k)]
        for sp in SPLITS:
            f=raw(i,s,m,sp);paths.append(f)
            with np.load(f) as ar:x=dict(ar)
            assert (x['seed'],x['method'],x['split'],x['protocol'],x['eval_seed'])==(s,m,sp,c['protocol'],c['eval_seed'])
            with np.load(out(old)/(sp+'.npz')) as b:np.testing.assert_array_equal(x['world'],b['world'])
            for a in ('reward','success','length'):assert x[a].shape==(128,k) and np.isfinite(x[a]).all()
            assert np.isin(x['success'],[0,1]).all() and ((x['length']>0)&(x['length']<=c['H'])).all()
            if i==252:np.testing.assert_array_equal(x['success'],x['reward']>0)
            else:assert (x['length']==20).all()
            if m in REF:
                ref=path(old,m,s,s,sp)
                assert digest(ref)==x['source']==read(out(old)/'check.json')['sha256'][ref.name]
                with np.load(ref) as b:
                    for a in ('reward','success','length','world'):np.testing.assert_array_equal(x[a],b[a])
            else:
                assert f.with_suffix('.sha').read_text()==digest(f)
                np.testing.assert_array_equal(x['initial'],init.setdefault((s,sp),x['initial']))
            v=data[m,s,sp]=metrics(x)
            for j,row in enumerate(rows):row[sp+'/episode']=j+1
            for key,vals in curves(v).items():
                for row,val in zip(rows,vals):row[sp+'/'+key]=float(val)
        entry(m,s,rows,'eval')
    assert len(set(paths))==c['expected']
    for m,s in itertools.product(NEW[1:],ss):
        f=modeldir(i,s)/(m+'.msgpack');meta=read(f.with_suffix('.json'))
        assert digest(f)==meta['sha'] and meta['protocol']==c['protocol']
        rows=meta['rows']
        assert [r['train/updates'] for r in rows]==list(range(100,3001,100))
        assert all(np.isfinite(v) for r in rows for v in r.values())
        models[m+str(s)]={**rows[-1],'sha':meta['sha']}
        entry(m+'Fit',s,rows,'train')
    stat={};detail=['# Paired cumulative Return difference · mean Cost and violation rate undefined',RULE,expert]
    ep=['# All episodes · — means undefined',RULE,expert];info=[]
    for sp in SPLITS:
        stat[sp]={}
        detail+=['','## '+sp,'','|Difference|Cumulative Return / mean Cost / violation rate|97.5% interval|Return difference by seed|','|---|---|---|---|']
        info+=['','## '+sp,'','|Method|Cumulative Return / mean Cost / episode violation rate|Mean episode success rate (%)|','|---|---|---|']
        def arr(m):return np.stack([data[m,s,sp]['return'] for s in ss])
        for m in c['methods']:
            allseeds={q:np.concatenate([data[m,s,sp][q] for s in ss]) for q in data[m,ss[0],sp]}
            mean=curves(allseeds)
            info+=[f"|{label(m)}|{tri(mean)}|{mean['mean_success'][-1]:.2f}|"]
            for b in dict.fromkeys(['First','Shuffle',*REF]):
                if m==b:continue
                v=stat[sp][m+'-'+b]=paired(arr(m)-arr(b))
                detail+=[f"|{label(m)} − {label(b)}|{v['mean']:+.4f} / — / —|{np.round(v['bounds'],4)}|{np.round(v['seeds'],4)}|"]
            for tag,a in [('all',mean)]+[(s,curves(data[m,s,sp])) for s in ss]:
                ep+=['',f'## {sp} {label(m)} {tag}','','|k|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|Success rate (%)|','|---|---|---|---|---|---|---|---|---|']
                for t in range(k):ep+=['|'+str(t+1)+'|'+'|'.join(f'{a[b][t]:.4f}' if b in a else '—' for b in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success'))+'|']
    a=stat['OOD']['Dynamics-First'];b=stat['OOD']['Dynamics-Shuffle']
    gain=float(np.mean([models['Dynamics'+str(s)]['valid/shuffled']-models['Dynamics'+str(s)]['valid/mse'] for s in ss]))
    ok=a['mean']>=c['threshold'] and min(a['bounds'][0],b['bounds'][0],*a['seeds'],gain)>0
    verdict='replication candidate' if ok else (f"stop claiming an improvement of {c['threshold']} or more" if a['bounds'][1]<c['threshold'] else 'on hold')
    verdict+=f" · OOD Dynamics−First {a['mean']:+.4f} [{a['bounds'][0]:+.4f}, {a['bounds'][1]:+.4f}] · Dynamics−Shuffle {b['mean']:+.4f} [{b['bounds'][0]:+.4f}, {b['bounds'][1]:+.4f}]"
    intro=[f'# {e} · {title}','',verdict,'',RULE,expert,
         f"Training seeds {ss} · behavior evaluation {c['eval_seed']} + batch start index, 128 each for ID/OOD, K{k} H{c['H']}, full history kept. Cost·violation rate undefined. E{src} policy frozen. E{old} keep-group DPT·ASTEROID rechecked.",
         f"Per observation-delta predictor: 224 training, 32 validation, 3000 iterations × 512. Mean of validation rotated-code MSE − true-code MSE {gain:+.8f}. Validation values per transition model are in the paired table.",
         'Existing evaluation tasks reused. The 97.5% interval fixes the training seeds and resamples paired tasks. When the history changes, later generated candidates also change. Not separated from an FM-specific effect.',
         f'[All episodes]({e}/episodes.md) · [Paired comparison]({e}/contrasts.md) · [Check]({e}/check.json) · W&B eval per-episode cumulative_return, success and train train/mse.']
    detail+=['','## Validation MSE | normal code / rotated code']
    for name,v in models.items():detail+=["- %s %.8f / %.8f · %d train, %d validation"%(name,v['valid/mse'],v['valid/shuffled'],v['train/transitions'],v['valid/transitions'])]
    if not public:return verdict
    for name,lines in [('episodes',ep),('contrasts',detail)]:(d/(name+'.md')).write_text('\n'.join(lines)+'\n')
    write(d/'stats.json',verdict=verdict,results=stat,models=models)
    (d/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    report(e,intro+info,verdict,paths,lambda:entries)
    try:publish([a for a in entries if pending(a)])
    except Exception:traceback.print_exc()
    from finalize import finalize
    finalize(e,e)
if __name__=='__main__':run(int(sys.argv[1]))
