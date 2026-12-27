"""Frozen confidence diagnostic. Nothing here changes actions."""
import fcntl,itertools,json,sys,traceback
from pathlib import Path
import numpy as np
from scipy.special import erfc,softmax
from fixed_trial import REPO,P,ROOT,read,write,digest,out,paused
from shape_publish import package,report
from main_review_watch import log
D=out(389)
PLAN=REPO/'research/protocols/20261224_push_risk.md'
BLOCKS=(386,387,388)
SPLITS=('ID','OOD')
SEEDS=tuple(range(90,96))
METHODS=('Native','Constant','Perm','SameBin','DPT','ASTEROID')
ES={str(i):read(out(i)/'manifest.json')['eval_seed'] for i in BLOCKS}
grid=np.linspace(-.156,.156,13)/.162
edges=np.r_[-np.inf,(grid[:-1]+grid[1:])/2,np.inf]
perms=np.array(list(itertools.permutations(range(4))))
eq=np.testing.assert_array_equal
def raw(i,s):return ROOT/'raw'/f'E{i}-{s}.npz'
def meta():
    files=[Path(__file__),PLAN,P/'shape_publish.py',P/'fixed_trial.py']
    for i in BLOCKS:
        files.extend(out(i)/k for k in ('manifest.json','check.json','ID.npz','OOD.npz','outcomes.npz'))
        for s in SEEDS:
            f=raw(i,s)
            assert read(out(i)/'check.json')['sha256'][f.name]==digest(f)
            files.append(f)
    return dict(experiment_id='E389',methods=METHODS,seeds=SEEDS,eval_seed=ES,attempt=1,baseline='Constant',
        comparison_suite='push_risk',comparison_variable='sigma_assignment',tags=['icrl-comparison','E389','push-risk'],
        evaluation_protocol='Offline E386-388 ID/OOD 3 x 256 x 4, K2 H<=500 retained',training_budget='zero',
        primary='OOD Native minus Constant and Perm concordance, matched bin guard',threshold='3pp, see registered.md',
        expected=6,template='offline split paired ranks, seed coverage, counterexamples',trigger='6 seed arrays, 36 diagnostic jobs',
        protocol=digest(PLAN),files={str(f.relative_to(REPO)):digest(f) for f in files})
def guard():
    if paused(389):raise SystemExit(8)
def verify():
    guard()
    assert digest(PLAN)==digest(D/'registered.md') and json.loads(json.dumps(meta()))==read(D/'manifest.json')
def risk(mu,sd,a):
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(sd)&(sd>0))
    return .5*(erfc((mu-edges[a])/(np.sqrt(2)*sd))+erfc((edges[a+1]-mu)/(np.sqrt(2)*sd)))
def average(x,axis):
    ok=np.isfinite(x)
    return np.divide(np.where(ok,x,0.).sum(axis),ok.sum(axis),out=np.full(ok.sum(axis).shape,np.nan),where=ok.sum(axis)>0)
def rank(r,h,same=None):
    valid=h[...,None]&~h[...,None,:]
    if same is not None:valid &= same[...,None]==same[...,None,:]
    x=r[...,None];y=r[...,None,:]
    return average(np.where(valid,100.*(x<y)+50.*(x==y),np.nan),(-2,-1))
def scores(mu,sd,a,hit,constant):
    own=risk(mu,sd,a)
    perm=risk(mu[:,None,:],sd[:,perms],a[:,None,:])
    # For pair (i,j), off[i,j] uses mean i with sigma j.
    off=risk(mu[:,:,None],sd[:,None,:],a[:,:,None])
    ok=hit[:,:,None]&~hit[:,None,:]&(a[:,:,None]==a[:,None,:])
    rev=off.transpose(0,2,1)
    swap=average(np.where(ok,100.*(off<rev)+50.*(off==rev),np.nan),(-2,-1))
    base=rank(own,hit,a)
    return dict(Native=rank(own,hit),Perm=rank(perm,hit[:,None,:]).mean(1),
        Constant=rank(risk(mu,constant,a),hit),SameBin=.5*(base+swap),Matched=base)
def block(i,s):
    result={}
    with np.load(raw(i,s)) as f,np.load(out(i)/'outcomes.npz') as o:
        assert int(f['seed'])==s and f['mu'].shape==f['sd'].shape==(2048,1)
        for j,sp in enumerate(SPLITS):
            sl=slice(j*1024,j*1024+1024)
            mu,sd=(f[k][sl].astype(float).reshape(256,4) for k in ('mu','sd'))
            with np.load(out(i)/(sp+'.npz')) as b:
                eq(b['q'],np.repeat(b['q'][::4],4,axis=0))
                assert not b['hit'][:,6].any()
                hit=b['hit'].astype(bool)
            def observed(m,a):
                val=o[f'{sp}_{s}_{m}']
                eq(a.ravel(),val[:,0])
                truth=hit[np.arange(1024),a.ravel()]
                eq(100.*truth,val[:,2])
                return truth.reshape(256,4)
            a=np.abs(mu[...,None]-grid).argmin(-1)
            z=observed('GaussianMean',a)
            vals=scores(mu,sd,a,z,float(f['median_sd']))
            for m in ('DPT','ASTEROID'):
                v=f[m+'_logits'][sl].astype(float)
                assert np.isfinite(v).all()
                y=observed(m,v.argmax(1))
                vals[m]=rank(-softmax(v,axis=-1).max(1).reshape(256,4),y)
            vals.update(mu=mu,sd=sd,action=a,success=z)
            result.update({f'{sp}_{i}_{k}':v for k,v in vals.items()})
    return result
def build(s):
    guard()
    f=raw(389,s)
    data=dict(seed=s,signature=digest(D/'manifest.json'))
    for i in BLOCKS:data.update(block(i,s))
    if not f.exists():write(f,**data)
    with np.load(f) as b:
        assert set(b.files)==set(data)
        for k,v in data.items():eq(b[k],v)
    return data
def summarize(x,ix):
    # x is block x seed x geometry. Retain all seed replicates in each resampled cluster.
    g=average(x,1)
    n=np.isfinite(g).sum(1)
    result=dict(n=n.tolist(),fraction=np.isfinite(x).mean((1,2)).tolist())
    if not n.min():return result
    v=average(g,1)
    samples=np.stack([average(a[b],1) for a,b in zip(g,ix)]).mean(0)
    if not np.isfinite(samples).all():return result
    lo,hi=np.percentile(samples,[2.5,97.5])
    return dict(result,mean=float(v.mean()),blocks=v.tolist(),lo=float(lo),hi=float(hi))
def decision(t):
    o=t['OOD'];i=t['ID'];keys=['GainConstant','GainPerm']
    vals=[q[k] for k in keys for q in (i,o)]+[o['Native']]
    if any('mean' not in v for v in vals):return 'on hold'
    if any(o[k]['hi']<3 or i[k]['hi']< -1 for k in keys) or o['Native']['hi']<50:return 'below practical threshold'
    if all(o[k]['mean']>=3 and o[k]['lo']>0 and min(o[k]['blocks'])>0 and i[k]['mean']>=-1 for k in keys) and o['Native']['lo']>50 and min(o['GainBin']['n'])>=50 and o['GainBin'].get('lo',-1)>0:return 'selection supported'
    return 'on hold'
def publish(data):
    stats={};curves={};jobs=[]
    rows=['|Split|Item|Concordance or difference|Geometry-paired 95% interval|Eligible geometries (in block order)|Block means|','|---|---|---|---|---|---|']
    details=['# E389 · Per-seed rank concordance and eligible fraction','', '|Split|Seed|Item|E386 / E387 / E388 concordance %|Eligible fraction %|','|---|---|---|---|---|']
    def fmt(xs):return ' / '.join(f'{x:.3f}' if np.isfinite(x) else '[unverified]' for x in xs)
    for j,sp in enumerate(SPLITS):
        ix=np.random.default_rng([2042450389,j]).integers(256,size=(3,10000,256))
        x={k:np.array([[data[s][f'{sp}_{b}_{k}'] for s in SEEDS] for b in BLOCKS]) for k in (*METHODS,'Matched')}
        for a,b in [('Native','Perm'),('Native','Constant'),('SameBin','Matched')]:eq(np.isnan(x[a]),np.isnan(x[b]))
        x.update(GainConstant=x['Native']-x['Constant'],GainPerm=x['Native']-x['Perm'],GainBin=x['Matched']-x['SameBin'])
        stats[sp]={}
        for m,y in x.items():
            t=stats[sp][m]=summarize(y,ix)
            value=f"{t['mean']:.3f}|[{t['lo']:.3f}, {t['hi']:.3f}]" if 'mean' in t else '[unverified]|[unverified]'
            rows.append(f"|{sp}|[heuristic] {m}|{value}|{t['n']}|{fmt(t.get('blocks',[]))}|")
            for l,s in enumerate(SEEDS):
                yy=y[:,l]
                v=average(yy,1)
                details.append(f'|{sp}|{s}|[heuristic] {m}|{fmt(v)}|{fmt(100*np.isfinite(yy).mean(1))}|')
                if m in METHODS:
                    for k in range(3):
                        point=curves.setdefault((m,s,k),dict(block=BLOCKS[k]))
                        point[sp+'/eligible_fraction']=float(np.isfinite(yy[k]).mean())
                        if np.isfinite(v[k]):point[sp+'/concordance']=float(v[k])
                        if m=='SameBin' and np.isfinite(v[k]):point[sp+'/matched_native']=float(average(x['Matched'][k,l],0))
    rule=PLAN.read_text().split('## Data and fixed method')[1].split('Registered as E389')[0].strip()
    for m,s in itertools.product(METHODS,SEEDS):
        md,series=package('E389','Push risk','Constant',m,s,[curves[m,s,k] for k in range(3)],eval_seed=ES,K=2,H=500,history='retained',rules=rule)
        md['config'].update(comparison_suite='push_risk',comparison_variable='sigma_assignment')
        jobs.append((md,series))
    verdict='signal that distinguishes contact failure by variance within the same geometry '+decision(stats)
    lines=['# E389 · Push Bar failure ranking · exploratory offline diagnostic','',verdict,'',rule,'','[heuristic] GainConstant·GainPerm are Native minus the respective control, in %p. [heuristic] GainBin is the Matched raw score minus the SameBin swap baseline within the same cell, in %p. Other rows are in %. [Seeds and eligibility rates](E389/details.md) · [Per-geometry aggregates](E389/statistics.json)','',*rows,'','W&B block, ID·OOD concordance, eligible_fraction.']
    (D/'details.md').write_text('\n'.join(details[:2]+[rule,'']+details[2:])+'\n')
    write(D/'statistics.json',**stats)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E389',lines,verdict,[raw(389,s) for s in SEEDS],lambda:jobs)
    log('E389 '+verdict)
def pipeline():
    verify()
    data={s:build(s) for s in SEEDS}
    verify()
    if not (D/'check.json').exists():publish(data)
    assert read(D/'check.json')['sha256']=={raw(389,s).name:digest(raw(389,s)) for s in SEEDS}
    try:
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E389','E389')
    log('E389 publication complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E389-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
        verify()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    else:raise ValueError
