"""Conditional assignment sensitivity, exact permutation expectation only."""
from pathlib import Path
from fixed_trial import REPO,ROOT,P,out,raw,read,digest,write,paused
from shape_publish import report,package
import numpy as np
import sys,os,json,fcntl,itertools,subprocess,time,traceback
D=out(302)
PLAN=REPO/'research/protocols/20261222_push_matching.md'
SPLITS=('ID','OOD')
SS=(52,53,54)
JOBS=list(itertools.product(SS,SPLITS))
KEYS=['matched_gap_pp','strict_gap_pp','overall_gain_pp','shared_n','strict_shared_n']
def source(s,m,sp):return raw(301,s,m,sp)
def dst(s,sp):return raw(302,s,'Matching',sp)
def meta():
    ck=read(out(301)/'check.json')
    files=[PLAN,Path(__file__),P/'shape_publish.py',out(301)/'check.json',out(301)/'bank.json']
    for s,sp in JOBS:
        for m in ['Joint','Guided']:
            p=source(s,m,sp)
            assert digest(p)==ck['sha256'][p.name]
            files.append(p)
    return dict(experiment_id='E302',baseline='permutation',comparison_suite='push_matching',comparison_variable='assignment',
        methods=['Matching'],seeds=SS,attempt=1,eval_seed=[2026610301,2026620301],K=2,H=500,retained_history=True,
        training_budget='offline 0 updates',evaluation_protocol='conditional assignment sensitivity on E301 attempt 2',trials_per_split=256,
        tags=['E302','icrl-comparison','push-matching'],threshold='half of observed overall_gain_pp',expected=6,primary='OOD matched_gap_pp',
        trigger='6 dual checked arrays',template='conditional paired gaps, seed cells',protocol=digest(PLAN),
        files={str(f.relative_to(REPO)):digest(f) for f in files})
def guard():
    if paused(302):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert digest(D/'registered.md')==digest(PLAN) and read(D/'manifest.json')==json.loads(json.dumps(meta()))
def get(sp):
    hashes=read(out(301)/'bank.json')
    hit=[]
    for i in range(256):
        f=ROOT/'raw/E301'/f'{sp}-{i:04d}.npz'
        assert hashes[f.name]==digest(f)
        with np.load(f) as b:hit.append(b['hit'])
    return np.stack(hit).astype(float)
def compute(s,sp,hit):
    with np.load(source(s,'Joint',sp)) as j,np.load(source(s,'Guided',sp)) as g:
        a,b=j['choice'],g['choice']
    np.testing.assert_array_equal(a[:,0],b[:,0])
    active=a[:,1]>=0
    np.testing.assert_array_equal(active,b[:,1]>=0)
    idx=np.where(active)[0]
    assert not hit[idx,a[idx,0]].any()
    x=a[idx,1];y=b[idx,1]
    true=hit[idx,y]
    delta=np.zeros((256,5))
    delta[idx,2]=100*(true-hit[idx,x])
    for k,key in enumerate([x,x+13*a[idx,0]]):
        for val in np.unique(key):
            r=np.flatnonzero(key==val)
            mat=hit[idx[r]][:,y[r]]
            freq=np.bincount(y[r],minlength=13)
            np.testing.assert_array_equal(mat.sum(1),hit[idx[r]]@freq)
            np.testing.assert_array_equal(np.diag(mat),true[r])
            delta[idx[r],k]=100*(true[r]-mat.mean(1))
            delta[idx[r],k+3]=len(r)>1
    return dict(delta=delta,first=a[:,0],before=a[:,1],after=b[:,1],seed=s,split=sp)
def run():
    guard()
    stats={};items={s:{} for s in SS}
    cells=['|Split|Seed|Original assignment−permutation %p|Match up to first contact %p|Total correction gain %p|Rows with multiple worlds|Multi-world rows matching up to first contact|','|---|---|---|---|---|---|---|']
    for k,sp in enumerate(SPLITS):
        hit=get(sp)
        vs=[]
        for s in SS:
            data=compute(s,sp,hit)
            p=dst(s,sp)
            if not p.exists():write(p,**data)
            with np.load(p) as r:
                for key,v in data.items():np.testing.assert_array_equal(v,r[key])
            v=data['delta']
            vs.append(v)
            row=np.r_[v[:,:3].mean(0),v[:,3:].sum(0)]
            items[s].update({sp+'/'+key:val for key,val in zip(KEYS,row)})
            cells.append(f'|{sp}|{s}|'+''.join(f'{val:.4f}|' for val in row))
        x=np.mean(vs,axis=0)[:,:3]
        ix=np.random.default_rng(2026640302+k).integers(256,size=(10000,256))
        stats[sp]=dict(mean=x.mean(0).tolist(),ci=np.quantile(x[ix].mean(1),[.025,.975],axis=0).tolist())
    p=stats['OOD'];threshold=p['mean'][2]/2
    assert threshold>0
    positive=all(r['OOD/matched_gap_pp']>0 for r in items.values())
    ok=p['mean'][0]>=threshold and p['ci'][0][0]>0 and positive and p['mean'][1]>0
    verdict='per-world correspondence first: candidate' if ok else 'simple-shift explanation first' if p['ci'][1][0]<threshold else 'on hold · correspondence contribution uncertain'
    rules=PLAN.read_text().split('## Method')[1].split('## Criteria')[0].strip()
    lines=['# E302 · Push Bar correction correspondence · post hoc offline diagnostic','',verdict,'',rules,'',
           'Descriptive 95% intervals with the permutation expectation of the E301 observation groups fixed. 10,000 resamples of worlds. [Per-seed table](E302/cells.md) · [Previous policy table](E301/episodes.md)','',
           '|Split|Original assignment−permutation %p|Match up to first contact %p|Total correction gain %p|','|---|---|---|---|']
    for sp,t in stats.items():
        lines.append('|'+sp+'|'+''.join(f"{m:+.4f} [{l:+.4f}, {h:+.4f}]|" for m,l,h in zip(t['mean'],*t['ci'])))
    jobs=[]
    for s,row in items.items():
        md,r=package('E302','Push matching','permutation','Matching',s,[row],K=2,H=500,history='E301 failure retained',rules=rules)
        md['config'].update(comparison_suite='push_matching',comparison_variable='assignment',eval_seed=[2026610301,2026620301])
        jobs.append((md,r))
    guard()
    files=[dst(*j) for j in JOBS]
    if not (D/'check.json').exists():
        (D/'cells.md').write_text('\n'.join(['# E302 · Per-seed diagnostics',rules,*cells])+'\n')
        write(D/'statistics.json',**stats)
        (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
        report('E302',lines,verdict,files,lambda:jobs)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in files}
    try:
        from length_finish import pending,publish
        publish([x for x in jobs if pending(x)])
    except Exception:traceback.print_exc()
    from finalize import finalize
    guard()
    finalize('E302','E302')
if __name__=='__main__':
    if sys.argv[1]=='register':
        assert not any(D.iterdir()) and not any(dst(*j).exists() for j in JOBS)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
