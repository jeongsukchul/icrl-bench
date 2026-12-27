"""Paired-world audit, registered decision and local reports."""
from code_access import *
from fixed_report import tri,metrics,curves,package,report,publish,pending
import json,traceback
def paired(x):
    per=x.sum(-1).mean(-1)
    d=x.sum(-1).mean(0)
    rng=np.random.default_rng(254)
    interval=np.percentile(d[rng.integers(len(d),size=(10000,len(d)))].mean(1),[1.25,98.75])
    return dict(mean=float(d.mean()),seeds=per.tolist(),bounds=interval.tolist())
def run(i,public=True):
    c=validate(i);d=out(i);e=f'E{i}';ss=c['seeds'];k=c['K'];old,src=FROM[i]
    title=c['comparison_suite']
    expert=('[training-only ground-truth reference] Task supervision and the goal/rule codes of the pre-split PPO Teacher. Possible exposure to the existing Teacher.' if i==254 else
            '[training-only ground-truth reference] 69-dimensional rule supervision. [heuristic] Rule and inventory planning expert during training. [heuristic] Valid-slot mask based on public inventory at inference. [heuristic] Episode success is a +15 submission.')
    expert+=' [heuristic] ASTEROID starts from expert demonstrations.'
    def label(m):
        return m+(' [ground-truth reference]' if m=='Truth' else '')+(' [mixed · includes heuristic]' if i==255 or m=='Wrong' else '')
    data={};paths=[];entries=[];models={};init={}
    def entry(method,s,rows,job):
        meta,_=package(e,title,'FM',method,s,rows,environment=title.split()[0],eval_seed=c['eval_seed'],
                 K=k,H=c['H'],trials_per_split=128,heuristic=RULE,expert=expert,retained_history=True,
                 evaluation_protocol=PLAN.name,protocol_sha=c['protocol'],source_experiment='E'+str(src))
        meta['job_type']=job;meta['tags']+=c['tags']
        meta['config'].update(comparison_suite=title,comparison_variable=c['comparison_variable'],training_budget=c['training_budget'],updates=0)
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
            if i==254:np.testing.assert_array_equal(x['success'],x['reward']>0)
            else:assert (x['length']==20).all()
            if m in REF:
                ref=path(old,m,s,s,sp)
                assert digest(ref)==x['source']==read(out(old)/'check.json')['sha256'][ref.name]
                with np.load(ref) as b:
                    for a in ('reward','success','length','world'):np.testing.assert_array_equal(x[a],b[a])
            else:
                assert f.with_suffix('.sha').read_text()==digest(f)
                ids=(np.arange(128)+int(m=='Wrong'))%128
                np.testing.assert_array_equal(ids,x['indices'])
                if m=='Truth':
                    init[s,sp]=x['code']
                    if i==255:np.testing.assert_array_equal(x['code'],x['world'])
                np.testing.assert_array_equal(x['code'],init[s,sp][ids])
                assert np.isfinite(x['code']).all()
            v=data[m,s,sp]=metrics(x)
            for j,row in enumerate(rows):row[sp+'/episode']=j+1
            for key,vals in curves(v).items():
                for row,val in zip(rows,vals):row[sp+'/'+key]=float(val)
        entry(m,s,rows,'eval')
    assert len(set(paths))==c['expected']
    stat={};detail=['# Paired cumulative Return difference · mean Cost and violation rate undefined',RULE,expert]
    ep=['# All episodes · — means undefined',RULE,expert];info=[]
    for sp in SPLITS:
        stat[sp]={}
        detail+=['','## '+sp,'','|Difference|Cumulative Return / mean Cost / violation rate|97.5% interval|Per-seed Return difference|','|---|---|---|---|']
        info+=['','## '+sp,'','|Method|Cumulative Return / mean Cost / episode violation rate|Mean episode success rate (%)|','|---|---|---|']
        def arr(m):return np.stack([data[m,s,sp]['return'] for s in ss])
        for m in c['methods']:
            allseeds={q:np.concatenate([data[m,s,sp][q] for s in ss]) for q in data[m,ss[0],sp]}
            mean=curves(allseeds)
            info+=[f"|{label(m)}|{tri(mean)}|{mean['mean_success'][-1]:.2f}|"]
            for b in dict.fromkeys(['FM','Wrong',*REF]):
                if m==b:continue
                v=stat[sp][m+'-'+b]=paired(arr(m)-arr(b))
                detail+=[f"|{label(m)} − {label(b)}|{v['mean']:+.4f} / — / —|{np.round(v['bounds'],4)}|{np.round(v['seeds'],4)}|"]
            for tag,a in [('all',mean)]+[(s,curves(data[m,s,sp])) for s in ss]:
                ep+=['',f'## {sp} {label(m)} {tag}','','|k|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|Success rate (%)|','|---|---|---|---|---|---|---|---|---|']
                for t in range(k):ep+=['|'+str(t+1)+'|'+'|'.join(f'{a[b][t]:.4f}' if b in a else '—' for b in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success'))+'|']
    a=stat['OOD']['Truth-FM'];b=stat['OOD']['Truth-Wrong']
    ok=a['mean']>=c['threshold'] and min(a['bounds'][0],b['bounds'][0],*a['seeds'])>0
    verdict='replication candidate' if ok else (f"stop claiming a ground-truth code improvement of {c['threshold']} or more" if a['bounds'][1]<c['threshold'] else 'on hold')
    verdict+=f" · OOD Truth−FM {a['mean']:+.4f} [{a['bounds'][0]:+.4f}, {a['bounds'][1]:+.4f}] · Truth−Wrong {b['mean']:+.4f} [{b['bounds'][0]:+.4f}, {b['bounds'][1]:+.4f}]"
    intro=[f'# {e} · {title}','',verdict,'',RULE,expert,
         f"Training seeds {ss} · behavior evaluation {c['eval_seed']} + batch start index, 128 each for ID/OOD, K{k} H{c['H']}, full history kept. Cost and violation rate undefined. E{src} policy frozen. E{old} retained arms FM·DPT·ASTEROID re-verified.",
         'Development tasks reused. The 97.5% interval fixes the training seeds and resamples paired tasks. The reference code may fall outside the training input distribution of the policy. The ground-truth reference is not an upper bound on the optimal policy.',
         f'[All episodes]({e}/episodes.md) · [Paired comparison]({e}/contrasts.md) · [Verification]({e}/check.json) · per-episode cumulative_return and success in W&B eval.']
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
