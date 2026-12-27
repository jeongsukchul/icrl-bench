"""Verify frozen E233 replay, paired next-trial effects, and full adaptation curves."""
from itertools import combinations, product
import json, sys, subprocess, time, traceback
import numpy as np
from seed_handoff import (out,E,D,ROOT,REPO,ES,PLAN,M,A,SPLITS,SEEDS,G,F,jobs,tag,dest,guard,
                          reference,log,digest,cell,modeldir)
from results import curves
from commit_report import metrics
from cross_success import prefix
from shape_publish import package,report
from length_finish import publish,pending

TITLE='DarkPointCorners seed handoff'
RULE='[mixed · includes heuristic] [heuristic] In evaluation, swap once when the episode of the first goal reach ends. If undiscovered, keep as is.'
TRAIN='[training-only ground-truth reference] Fixed Teacher that knows the full map. [heuristic] The initial ASTEROID collection is expert demonstration.'
PAIR=list(combinations(SEEDS,2))
def read(j,sp,protocol):
    s,d,m,t=j
    ref=reference(s,d,d,sp)
    with np.load(dest(*j,sp)) as f:x=dict(f)
    assert (x['seed'],x['donor'],x['method'],x['recipient_seed'],x['split'],x['eval_seed'],x['protocol'])==(*j,sp,ES,protocol)
    for k in (*G,'stamp','common'):np.testing.assert_array_equal(x[k],ref[k])
    np.testing.assert_array_equal(prefix(x['success']),x['common'])
    for k in F:
        assert x[k].shape==(256,20) and np.isfinite(x[k]).all()
        np.testing.assert_array_equal(x[k][x['common']],ref[k][x['common']])
    if s==t:
        old=reference(s,d,m,sp)
        for k in F:np.testing.assert_array_equal(x[k],old[k])
    assert ((x['length']>=1)&(x['length']<=75)).all() and (x['cost']>=0).all()
    np.testing.assert_array_equal(x['success'],x['reward'])
    return metrics(x)

def entry(j,data):
    s,d,m,t=j
    rows=[dict(episode=i+1) for i in range(20)]
    for sp,x in data.items():
        for i,row in enumerate(rows):row[sp+'/episode']=i+1
        for k,v in curves(x).items():
            for r,num in zip(rows,v):r[sp+'/'+k]=float(num)
    meta,_=package('E233',TITLE,A,tag(*j),s,rows,donor=d,recipient=m,recipient_seed=t,
                   environment='DarkPointCorners',eval_seed=ES,trials_per_split=256,K=20,H=75,
                   retained_history=True,evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),
                   source_experiment='E179',heuristic=RULE,expert=TRAIN)
    meta['job_type']='eval'
    meta['config'].update(comparison_suite=TITLE,comparison_variable='recipient model and seed',training_budget='frozen')
    meta['tags']+=['paired-eval','frozen','heuristic-switch','seed-crossover']
    return meta,rows

def vector(x):
    return np.stack([x[k] for k in ('return','cost','violation')],axis=-1)
def cumulative(x):
    v=vector(x).mean(1)
    v[:,0]*=20
    return v
def fmt(arr):
    return ' / '.join(f'{v:.3f}' for v in arr)
def interval(v):
    return f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
def paired(data,m,weights):
    rows=[]
    per=[]
    boot=[]
    for s,t in PAIR:
        ys=[];first=[]
        for u,v in ((s,t),(t,s)):
            same=data[u,m,m,u]
            cross=data[u,m,m,v]
            a=same['success']>0
            tau=np.where(a.any(1),a.argmax(1),20)
            first.append(tau)
            ys.append((vector(same)-vector(cross))[np.arange(256),np.minimum(tau+1,19)])
        mask=np.maximum(*first)<19
        aligned=mask&(first[0]==first[1])
        diff=.5*(ys[0]+ys[1])
        n=int(mask.sum())
        if n==0:raise ValueError('no shared worlds')
        den=weights@mask.astype(float)
        boot.append(np.divide(weights@(diff[:,0]*mask),den,out=np.full(len(den),np.nan),where=den>0))
        per.append(diff[mask].mean(0))
        rows.append((s,t,n,fmt(per[-1]),int(aligned.sum()),fmt(diff[aligned].mean(0)) if aligned.any() else '—'))
    mean=np.mean(per,axis=0)
    samples=np.mean(boot,axis=0)
    ci=100*np.r_[mean[0],np.nanpercentile(samples,[2.5,97.5])]
    return rows,mean,ci,np.array(per),int(np.isnan(samples).sum())

def decide(primary):
    rows,mean,ci,per,_=primary['OOD']
    valid=min(r[2] for a in primary.values() for r in a[0])>=30
    safe=all(a[1][1]/75<=.01 and a[1][2]<=1 for a in primary.values())
    verdict='on hold'
    if valid and ci[0]>=5 and ci[1]>0 and np.all(per[:,0]>0) and primary['ID'][1][0]>=-.05:
        verdict='checkpoint-dependent support candidate'
    elif valid and ci[2]<5:verdict='claim of an effect of 5%p or more stopped'
    return f'ASTEROID {verdict} · OOD next-episode success rate keep−swap {interval(ci)}%p · relative safety limit on both splits '+('met' if safe else 'not met')

def build(data):
    pairs=['# Paired comparison','',RULE,'','Keeping the same model − swapping to a successor model on the same collection history. K20 overall difference including undiscovered.','',
           '|Split|Collector|Successor|Cumulative Return difference / mean Cost difference / episode violation rate difference (%p)|','|---|---|---|---|']
    detail=['# Next-episode difference per seed pair','',RULE,'','Keep−swap, both directions equally weighted. Same time point is the post-hoc subgroup matching up to the first successful episode.','',
            '|Split|Method|Seed pair|Maps|Return / Cost / violation rate (%p)|Same-time count|Same-time Return / Cost / violation rate (%p)|','|---|---|---|---|---|---|---|']
    episodes=['# All episodes · '+TITLE,'',RULE,'','|Split|Collector|Successor|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Episode violation %|','|---|---|---|---|---|---|---|---|---|---|---|']
    seeds=['# Results per training seed','',RULE,'','|Split|Collector|Seed|Successor|Seed|Cumulative Return / mean Cost / episode violation rate (%)|','|---|---|---|---|---|---|']
    primary={}
    nextrows=['|Split|Method|Maps per pair|Next success rate difference %p [95%]|Next Return / Cost / violation rate difference (%p)|Empty resamples|','|---|---|---|---|---|---|']
    summary=['|Split|Collector|Successor|Cumulative Return / mean Cost / episode violation rate (%)|','|---|---|---|---|']
    rng=np.random.default_rng(233)
    for sp in SPLITS:
        w=np.array([np.bincount(a,minlength=256) for a in rng.integers(0,256,(4000,256))],float)
        x={j:data[j][sp] for j in jobs()}
        for j,v in x.items():
            s,d,m,t=j
            seeds.append(f'|{sp}|{d}|{s}|{m}|{t}|{fmt(cumulative(v).mean(0))}|')
        for d in M:
            a=paired(x,d,w)
            if d==A:primary[sp]=a
            rr,mean,ci,per,empty=a
            counts='/'.join(str(r[2]) for r in rr)
            nextrows.append(f'|{sp}|{d}|{counts}|{interval(ci)}|{fmt(mean)}|{empty}|')
            for s,t,n,v,k,b in rr:detail.append(f'|{sp}|{d}|{s}–{t}|{n}|{v}|{k}|{b}|')
            for target in (*M,'other seed'):
                sub=[j for j in jobs() if j[1]==d and (('other seed' if j[0]!=j[3] else j[2])==target)]
                assert len(sub)==(6 if target=='other seed' else 3)
                allx={k:np.concatenate([x[j][k] for j in sub]) for k in x[sub[0]]}
                c=curves(allx)
                summary.append(f'|{sp}|{d}|{target}|{fmt(cumulative(allx).mean(0))}|')
                if target!=d:
                    delta=np.mean([cumulative(x[s,d,d,s])-cumulative(x[s,d,m,t]) for s,_,m,t in sub],axis=(0,1))
                    pairs.append(f'|{sp}|{d}|{target}|{fmt(delta)}|')
                for i in range(20):
                    vals='|'.join(f'{c[k][i]:.4f}' for k in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation'))
                    episodes.append(f'|{sp}|{d}|{target}|{i+1}|{vals}|')
    verdict=decide(primary)
    info=['# E233 · DarkPointCorners training-seed swap after the first success','',verdict,'',RULE,TRAIN,
          '',f'E179 frozen · training 42·43·44, evaluation {ES}, 256 maps each for ID and OOD, K20 H75, full history kept, budget restored every episode. Goal absolute values and the coordinates of 8 hazard zones are public. No additional training.',
          '','The primary contrast is ASTEROID keep − other seed of the same method. Maps where both succeeded within 19 episodes are paired, and at the episode after each one first succeeds, both directions and the three seed pairs are averaged equally. A positive difference means the keep side is larger. FM and DPT are auxiliary.',
          '',*nextrows,'','This is a development diagnostic in which the primary method was chosen after seeing the existing E214 intersection size. The 4,000-draw paired map resampling interval does not reflect training-seed uncertainty. Differing success times and paths, training data and selection bias remain. The effect of memory or multimodality cannot be isolated from this result alone.',
          '', '[All episodes](E233/episodes.md) · [Per seed](E233/seeds.md) · [Paired differences](E233/contrasts.md)',
          '', 'K20 results including all maps. Other seed is the mean of the remaining two seeds of the same method. A successor model shown by method name used the seed with the same number as the collector.','',*summary]
    return verdict,info,{'episodes':episodes,'seeds':seeds,'contrasts':detail+['']+pairs}

def finish():
    protocol=guard()
    for m in M:
        ck=json.loads((D/('identity-'+m+'.json')).read_text())
        assert ck==dict(method=m,protocol=protocol,seed=42,split='ID',source=digest(cell(214,42,m,m,'ID')))
    weights=json.loads((out(214)/'weights.json').read_text())
    for s,m in product(SEEDS,M):assert digest(modeldir(179,s)/(m+'.msgpack'))==weights[f'{s}/{m}']
    paths=[dest(*j,sp) for j in jobs() for sp in SPLITS]
    assert len(paths)==len(set(paths))==90 and [p.name for p in paths]==json.loads((D/'manifest.json').read_text())['expected']
    data={j:{sp:read(j,sp,protocol) for sp in SPLITS} for j in jobs()}
    verdict,info,tables=build(data)
    for name,lines in tables.items():(D/(name+'.md')).write_text('\n'.join(lines)+'\n')
    entries=[entry(j,v) for j,v in data.items()]
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    report('E233',info,verdict,paths,lambda:entries)
    log('E233 verification · '+verdict)
    try:
        publish([a for a in entries if pending(a)])
    except Exception:traceback.print_exc()
    try:
        text='Review only. Do not run commands. Review the primary contrast and confounds.\n'+PLAN.read_text()+'\n'+'\n'.join(info+tables['contrasts'])+'\n'+(REPO/'studies/families/seed_handoff.py').read_text()
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=text,text=True,capture_output=True,timeout=100)
        (ROOT/'checks/E233-review.err').write_text(r.stderr+('' if r.returncode==0 else r.stdout))
        if r.returncode==0:(ROOT/'checks/E233-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as exc:log('Fable unverified '+str(exc))
    from finalize import finalize
    finalize('E233','E233')
if __name__=='__main__' and sys.argv[1:]==['finish']:finish()

def stream():
    import fcntl
    from results import rid
    with (D/'stream.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            protocol=guard()
            if (D/'check.json').exists():return
            missing=[]
            for j in jobs():
                receipt=ROOT/'reports/wandb'/(rid('E233',tag(*j),j[0])+'.json')
                if receipt.exists():continue
                missing.append(j)
            if not missing:return
            batch=[entry(j,{sp:read(j,sp,protocol) for sp in SPLITS}) for j in missing if all(dest(*j,sp).exists() for sp in SPLITS)]
            if batch:
                try:
                    publish(batch)
                    log(f'E233 local W&B · all-episode verification of {45-len(missing)+sum(not pending(b) for b in batch)}/45 policy·seed combinations. Same reuses E214, Plus is the new seed swap.')
                except Exception:
                    traceback.print_exc()
                    time.sleep(120)
            time.sleep(30)
if __name__=='__main__' and sys.argv[1:]==['stream']:stream()
