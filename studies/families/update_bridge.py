"""E275. Offline falsification from archived paired records only."""
import fcntl, itertools, json, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
from prefix_spec import REPO, ROOT, SEEDS, SPLITS, digest, out, raw, write
from main_review_watch import paused
from shape_publish import package, report
D=out(275)
PLAN=REPO/'research/protocols/20261222_update_bridge.md'
TASK=('DarkPoint','HiddenRoute')
SOURCES=('DPTFull','ASTEROIDFull')
HEADS=('FM','Gaussian','GMM4')
MODELS=tuple(v+h for v in ('Full','Goal') for h in HEADS)
ARMS=tuple(c+h for c in ('Base','First','Sham') for h in (*HEADS,'Point'))
pairs=itertools.product
def read(p):return json.loads(p.read_text())
def log(m):
    line=time.strftime('%F %T KST')+' | E275 '+m
    print(line,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
def meta():
    files=[Path(__file__),PLAN]+[out(i)/f for i in (124,129) for f in ('check.json','registered.md')]
    files.extend(Path(__file__).parent/f for f in ('context_probe.py','context_spec.py','residual_129.py','reward_fit.py','control_run.py'))
    src={}
    for i,methods in ((124,MODELS),(129,(*SOURCES,*ARMS))):
        sha=read(out(i)/'check.json')['sha256']
        for task,s,m,sp in pairs(TASK,SEEDS,methods,SPLITS):
            name=raw(i,s,task+m,sp).name
            src[name]=sha[name]
    assert len(src)==240
    return dict(experiment_id='E275',attempt=1,methods=list(MODELS),seeds=list(SEEDS),
        baseline='FullGaussian',comparison_suite='update_bridge',comparison_variable='first_success_response',
        training_budget='archived only, zero updates',tags=['icrl-comparison','diagnostic','E275'],
        evaluation_protocol='E124 and E129 paired within panel only',eval_seed=[2026123124,2026123129],
        trials_per_split=256,K=20,H=75,retained_history=True,controls=list(SOURCES+ARMS),
        expected=6,trigger='verified 240 inputs and 6 derived arrays',template='paired A, D, controls and seed checks',
        inputs=src,sha256={str(p.relative_to(REPO)):digest(p) for p in files})
def guard():
    if paused(D):raise SystemExit(8)
    assert digest(D/'registered.md')==digest(PLAN)
    assert meta()==read(D/'manifest.json')
def data(i,task,s,m,sp,src):
    p=raw(i,s,task+m,sp)
    assert digest(p)==src[p.name],p
    with np.load(p,allow_pickle=False) as f:a=dict(f)
    for k,v in dict(seed=s,split=sp,method=task+m if i==124 else m,task=80+TASK.index(task),
        eval_seed=2026123000+i,protocol=digest(out(i)/'registered.md')).items():
        np.testing.assert_array_equal(a[k],v)
    return a
def centers(y,z):
    v=z.astype(float)
    err=(v.mean(axis=1)-y)**2
    spread=v.var(axis=1)
    np.testing.assert_allclose(err+spread,((v-y[:,None])**2).mean(1),atol=1e-12)
    return np.stack((err.mean(1),spread.mean(1)),1)
def extract(task,s,src):
    obj={}
    for sp in SPLITS:
        ref={}
        for m in MODELS:
            a=data(124,task,s,m,sp,src)
            for donor in SOURCES:
                u=donor+'_'
                for k in ('index','goal','worlds','lengths','first_episode','prefix_hash','reward','length'):
                    np.testing.assert_array_equal(ref.setdefault(u+k,a[u+k]),a[u+k])
                ix=a[u+'index']; y=a[u+'goal'].astype(float)
                np.testing.assert_array_equal(np.where((a[u+'reward']==1).any(1))[0],ix)
                np.testing.assert_array_equal(np.diff(a[u+'lengths'][:,:2],axis=1),np.ones((len(ix),1)))
                w=a[u+'worlds'][ix]
                np.testing.assert_allclose(y,w[:,0]/1.5 if task==TASK[0] else w[:,1:2],atol=1e-6)
                mat=np.full((256,2,2),np.nan)
                for phase in (0,1):
                    z=a[u+'draws'+str(phase)][:,0]
                    assert z.shape==(len(ix),32,y.shape[1]) and np.isfinite(z).all()
                    mat[ix,phase]=centers(y,z)
                    np.testing.assert_allclose(abs(z-y[:,None]).mean((1,2)),a[u+'stats'+str(phase)][:,0],atol=2e-6)
                obj[f'{sp}_{donor}_{m}']=mat
        obj[sp+'_world124']=ref['ASTEROIDFull_worlds']
        np.testing.assert_array_equal(obj[sp+'_world124'],ref['DPTFull_worlds'])
        common={}
        for m in SOURCES+ARMS:
            a=data(129,task,s,m,sp,src)
            for k in ('world','budget','keys' if task==TASK[0] else 'starts'):
                np.testing.assert_array_equal(common.setdefault(k,a[k]),a[k])
            r,c,l=a['reward'],a['cost'],a['length']
            assert r.shape==c.shape==l.shape==(256,20) and np.isin(r,(0,1)).all()
            assert np.isfinite(c).all() and (c>=0).all() and ((l>=1)&(l<=75)).all()
            np.testing.assert_array_equal(r,a['success'])
            x=np.stack((r,c,c>a['budget'][:,None],l),2).astype(float)
            obj[sp+'_'+m]=x
            if m.startswith(('First','Sham')):
                base=obj[sp+'_Base'+m[5 if m.startswith('First') else 4:]]
                before=(base[:,:,0].cumsum(1)-base[:,:,0])==0
                np.testing.assert_array_equal(x[before],base[before])
        obj[sp+'_world129']=common['world']
        obj[sp+'_budget']=common['budget']
    return obj
def summarize(v,seed):
    mask=np.isfinite(v)
    n=mask.sum(1)
    if not n.min():return None
    values=np.nan_to_num(v)
    means=values.sum(1)/n
    rng=np.random.default_rng(seed)
    boot=[]
    for _ in range(20):
        ix=rng.integers(0,256,(500,256))
        counts=mask[:,ix].sum(2)
        good=(counts>0).all(0)
        boot.append((values[:,ix].sum(2)[:,good]/counts[:,good]).mean(0))
    z=np.concatenate(boot)
    if n.min()>=20:assert len(z)==10000
    lo,hi=np.quantile(z,[.025,.975])
    return dict(n=n.tolist(),seeds=means.tolist(),avg=means.mean(),lo=lo,hi=hi)
def decide(stats):
    if any(not a or min(a['n'])<20 for a in stats):return 'primary contrast on hold (insufficient samples)'
    if any((a['hi']<.05 if i%2 else a['hi']<=0) for i,a in enumerate(stats)):
        return 'extension to a common explanation for both tasks stopped'
    if all(a['lo']>0 and min(a['seeds'])>0 and (not i%2 or a['avg']>=.05) for i,a in enumerate(stats)):
        return 'candidate for reviewing a center-position intervention on the same history'
    return 'on hold'
def next_record(base,arm):
    # The first +1 episode is one-based. Its numeric value indexes the next episode.
    t=base[:,:,:,0].argmax(2)+1
    mask=(t<20)&(base[:,:,:,0].max(2)>0)
    i,j=np.where(mask)
    result=np.full((*mask.shape,3),np.nan)
    result[i,j]=arm[i,j,t[i,j],:3]
    return result
def calc(task,records):
    a={k:np.stack([v[k] for v in records]) for k in records[0]}
    for sp,i in pairs(SPLITS,(124,129)):
        w=a[f'{sp}_world{i}']
        np.testing.assert_array_equal(w,np.broadcast_to(w[0],w.shape))
    W,B=HEADS[:2] if task==TASK[0] else HEADS[1::-1]
    out={}
    for sp in SPLITS:
        for donor in SOURCES:
            def improvement(m):
                x=a[f'{sp}_{donor}_{m}']
                return x[:,:,0]-x[:,:,1]
            def gap(v):return improvement(v+B)-improvement(v+W)
            out[sp+'_'+donor]=gap('Full')-gap('Goal')
        for h in (*HEADS,'Point'):
            for kind in ('First','Sham','Base'):
                out[sp+'_'+kind+h]=next_record(a[sp+'_Base'+h],a[sp+'_'+kind+h])
        def correction(h):return out[sp+'_First'+h]-out[sp+'_Base'+h]
        out[sp+'_D']=correction(W)-correction(B)
    k=2026141275+2*TASK.index(task)
    return a,out,[summarize(out['OOD_ASTEROIDFull'][:,:,0],k),summarize(out['OOD_D'][:,:,0],k+1)]
def cell(x):return f'{x[0]:+.4f} / {x[1]:+.4f} / {100*x[2]:+.3f}'
def display(v):
    return ' / '.join(f'{x:+.5f}' for x in v)
def pooled(x):
    return np.asarray([y[np.isfinite(y[...,0])].mean(0) for y in x if np.isfinite(y[...,0]).any()]).mean(0)
def finish():
    stats=[];entries=[];paths=[];summary=[]
    table=['# E275 · Contrast before and after the first success in existing data','',
           '[Rules and design](registered.md) · [All episodes of the original run](../E129/episodes.md)','',
           'Center squared error / sample variance, just before and just after the transition. Map mean within the same seed. Missing values were not replaced with 0.','',
           '|Task|Split|Source|Seed|Representation and method|Count|Before|After|','|---|---|---|---|---|---:|---|---|']
    curves=['# E275 · Recomputation of the E129 runs','',
            'Each cell is cumulative Return / mean Cost / episode violation rate (%) and paired differences are in %p. [E129 all episodes](../E129/episodes.md) · [Hand-written rules and sources](registered.md)','',
            '|Task|Split|Method|Outcome|Δ DPTFull|Δ ASTEROIDFull|','|---|---|---|---|---|---|']
    labels=lambda m:m if m in SOURCES else m+' [mixed · includes heuristic]'
    for task in TASK:
        rec=[]
        for s in SEEDS:
            p=raw(275,s,task,'paired')
            paths.append(p)
            with np.load(p) as f:rec.append(dict(f))
        a,o,tests=calc(task,rec)
        stats.extend(tests)
        summary+=['','## '+task+' · OOD','']
        for x,test in zip(('A difference-in-differences of center update','D correction-gain difference at the episode after the first success'),tests):
            if test is None:
                summary+=[x+' missing'];continue
            summary+=[f"{x} {test['avg']:+.5f} [{test['lo']:+.5f}, {test['hi']:+.5f}]. Per seed {display(test['seeds'])}. Count {test['n']}.",'']
        for sp in SPLITS:
            for donor in SOURCES:
                v=o[sp+'_'+donor]
                summary+=[f'{sp} {donor} center / spread update contrast {display(pooled(v))} · valid count per seed {np.isfinite(v[:,:,0]).sum(1).tolist()}','']
            d=o[sp+'_D']
            summary+=[f'{sp} D [mixed · includes heuristic] episode Return / mean Cost / violation-rate difference (%p) {cell(pooled(d))}.','']
            def score(m):
                y=a[sp+'_'+m][:,:,:,:3]
                return y.mean((0,1,2))*[20,1,1]
            for m in SOURCES+ARMS:
                v=score(m)
                curves.append(f'|{task}|{sp}|{labels(m)}|{cell(v)}|{cell(v-score(SOURCES[0]))}|{cell(v-score(SOURCES[1]))}|')
            keep=np.isfinite(d[:,:,0])
            for h in HEADS[:2]:
                b=o[sp+'_Base'+h]
                for arm in ('First','Sham'):
                    val=np.where(keep[:,:,None],o[sp+'_'+arm+h]-b,np.nan)
                    summary+=[f'{sp} {arm}−Base {h} [mixed · includes heuristic] {cell(pooled(val))}.','']
        for j,s in enumerate(SEEDS):
            for m in MODELS:
                rows=[dict(phase=i) for i in range(2)]
                for sp,donor in pairs(SPLITS,SOURCES):
                    y=a[f'{sp}_{donor}_{m}'][j]
                    keep=np.isfinite(y[:,0,0])
                    for phase in (0,1):
                        prefix=sp+'/'+donor+'/'
                        rows[phase][prefix+'n']=int(keep.sum())
                        if keep.any():
                            center,spread=y[keep,phase].mean(0)
                            rows[phase].update({prefix+'center_mse':center,prefix+'spread':spread})
                    t=[display(v) for v in y[keep].mean(0)] if keep.any() else ['missing']*2
                    table.append(f'|{task}|{sp}|{donor}|{s}|{m}|{keep.sum()}|{t[0]}|{t[1]}|')
                meta0,_=package('E275','First success response',task+'FullGaussian',task+m,s,rows,
                       K=20,H=75,history='retained',eval_seed=2026123124,task=task,trials_per_split=256)
                meta0['config'].update(comparison_suite='update_bridge',comparison_variable='first_success_response')
                entries.append((meta0,rows))
    assert len(entries)==36
    verdict=decide(stats)
    lines=['# E275 · Value of the position information and correction gained from the first success','',f'**{verdict}**','',
           'Offline post hoc diagnostic. The original E124·129 verdicts stand. A is in squared-coordinate units, D is the difference-in-differences of episode success rate (1=100%p). Positive values are the expected direction. Seeds in order 42·43·44. Sample variance uses denominator 32.','',
           '[Before/after per seed](E275/centers.md) · [Existing-run contrasts](E275/controls.md) · [All episodes](E129/episodes.md) · [Pre-set criteria](E275/registered.md) · [Verification](E275/check.json)','',
           'In D the time of first success differs by method. Whether the estimator ranking on the same history caused the action difference is [unverified]. Since the direction was set after seeing repeated maps and existing results, it is limited to exploration.',
           *summary,'',PLAN.read_text().split('## Data and contrasts')[1].split('## Publication')[0]]
    (D/'centers.md').write_text('\n'.join(table)+'\n')
    (D/'controls.md').write_text('\n'.join(curves)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,allow_nan=False,ensure_ascii=False))
    write(D/'statistics.json',contrasts=stats,verdict=verdict)
    report('E275',lines,verdict,paths,lambda:entries)
    log(verdict)
def pipeline():
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        src=read(D/'manifest.json')['inputs']
        for task,s in pairs(TASK,SEEDS):
            guard()
            p=raw(275,s,task,'paired')
            obj=extract(task,s,src)
            if not p.exists():write(p,**obj)
            with np.load(p) as f:
                assert set(f.files)==set(obj)
                for k,v in obj.items():np.testing.assert_array_equal(f[k],v)
            log(f'{task} s{s} cross-check with 40 raw-data files complete')
        if not (D/'check.json').exists():finish()
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=180,check=True)
        except Exception:traceback.print_exc()
        guard()
        from finalize import finalize
        finalize('E275','E275')
        log('publication complete')
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        assert not paused(D) and not list((ROOT/'raw').glob('E275-*.npz'))
        m=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**m)
    elif arg=='pipeline':pipeline()
    elif arg=='sync':
        from length_finish import publish,pending
        publish([v for v in read(D/'entries.json') if pending(v)])
    else:raise ValueError(arg)
