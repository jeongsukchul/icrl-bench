"""E278: frozen training-history response and exposure reconstruction."""
import fcntl, json, os, sys, subprocess, time, traceback
from pathlib import Path
import numpy as np
import darkpoint_center as prev
from prefix_spec import REPO,ROOT,SEEDS,digest,modeldir,out,raw,write
from shape_publish import package,report
from main_review_watch import paused
P=Path(__file__).parent
D=out(278)
PLAN=REPO/'research/protocols/20261222_training_hit.md'
DATA=REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz'
ARCH=ROOT.parent/'transfer_interventions_1217/estimator/inputs'
AUDIT=out(123)/'audit/80_42.json'
METHODS=('Gaussian','FM')
ES=2026141278
BS=2026151278
read=prev.read

def log(s):
    line=time.strftime('%F %T KST')+' | E278 '+s
    print(line,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)

def meta():
    files=[Path(__file__),PLAN,DATA,ARCH/'fit.json',ARCH/'split.json',AUDIT,out(123)/'registered.md']
    files += [P/(m+'.py') for m in ('prefix_spec','prefix_run','prefix_world','prefix_model','reward_fit','reward_transfer','reward_audit','e30_train','commit_direct','darkpoint_center','shape_publish')]
    assert digest(DATA)==read(ARCH/'fit.json')['sha256']
    for s in SEEDS:
        inputs=[]
        for m in METHODS:
            path=modeldir(123,s)/('DarkPoint'+m+'.msgpack')
            files.extend([path,path.with_suffix('.json'),path.with_suffix('.input.json')])
            assert digest(path)==read(path.with_suffix('.json'))['sha']
            r=read(path.with_suffix('.input.json'))
            assert r['source']==digest(P/'reward_fit.py') and r['seed']==s and r['kind']==m
            assert (r['n_steps'],r['length'],r['archive_n'],r['targets'])==(798697,1500,648,18)
            inputs.append((r['sha256'],r['shared_init']))
        assert inputs[0]==inputs[1]
    return dict(experiment_id='E278',attempt=1,baseline='Gaussian',methods=list(METHODS),comparison_suite='training_hit',
        comparison_variable='estimator_seed',seeds=list(SEEDS),eval_seed=ES,bootstrap_seed=BS,training_budget='E123 frozen at 2000, zero updates',
        evaluation_protocol='E30 train public prefixes before and after first success with a following query',K=20,H=75,
        retained_history=True,tasks=648,expected=3,tags=['icrl-comparison','diagnostic','E278'],
        template='paired training response and replayed exposure counts',trigger='3 arrays checked and sampler replay cross-checked',
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})

def guard(full=False):
    if paused(D) or paused(ARCH.parents[1]):raise SystemExit(8)
    assert os.environ['JAX_PLATFORMS']=='cpu' and not os.environ['CUDA_VISIBLE_DEVICES']
    record=read(D/'manifest.json')
    assert digest(PLAN)==digest(D/'registered.md')==record['sha256'][str(PLAN.relative_to(REPO))]
    assert digest(Path(__file__))==record['sha256'][str(Path(__file__).relative_to(REPO))]
    if full:assert record==meta()

def data():
    from reward_audit import data as archived
    x,_,_,z,lo,end=archived(80,42)
    ids=np.asarray(read(ARCH/'split.json')['train'])
    with np.load(DATA) as f:
        q=f['frames'][ids]
        v=f['valid'][ids]
        np.testing.assert_array_equal(z,f['layout'][ids].reshape(-1,18)/1.5)
    assert np.unique(ids).size==648 and not lo.any() and end.sum()==798697
    np.testing.assert_array_equal(v,np.arange(1500)<end[:,None])
    assert (q[:,0,27:]==0).all() and (q[:,:,29][v]>=0).all()
    np.testing.assert_array_equal((q[:,:,29]*v).sum(1),np.full(648,19))
    # The outcome of the final valid action is never a previous transition.
    for i,l in enumerate(end):
        np.testing.assert_array_equal(x[i,:l-1,:27],q[i,:l-1,:27])
        np.testing.assert_array_equal(x[i,:l-1,27:],q[i,1:l][:,[32,33,30,31,28,29,27]])
    hit=(q[:,:,27]==1)&v
    assert np.all(q[:,:,29][hit]==1)
    first=np.where(hit.any(1),hit.argmax(1),end)
    keep=np.flatnonzero(first<end)
    ref=read(AUDIT)
    assert len(keep)==ref[1][0]['n']==580 and first[keep].min()>=1
    np.testing.assert_allclose([hit.sum()/end.sum(),np.mean((end-first)/end)],[ref[0]['hit'],ref[0]['seen']])
    assert np.all(x[keep,first[keep]-1,-1]==1)
    return x,dict(index=ids,end=end,hit=hit,first=first,eligible=keep,goal=z[keep,:2],protocol=digest(PLAN))

def sampling(s,end):
    import jax,jax.numpy as j
    from prefix_run import sample
    from prefix_world import key
    n=len(end)
    # Return the row and query indices via the original sampler's z and q outputs.
    dummy=j.zeros((n,1500,1))
    meta=(dummy,j.broadcast_to(j.arange(1500),(n,1500)),dummy,j.arange(n),j.zeros(n,'i'),j.asarray(end))
    def recover(i):
        _,_,t,row,_=sample(meta,key(s,i+300),1500,j.int32(n))
        return row,t
    r,t=map(np.asarray,jax.jit(jax.vmap(recover))(j.arange(2000)))
    @jax.jit
    def repeat(times):
        def one(_,i):
            k=jax.random.fold_in(jax.random.PRNGKey(s),i+300)
            a,b=jax.random.split(k)
            row=jax.random.randint(a,(64,),0,n)
            return None,(row,jax.random.randint(b,(64,),0,j.asarray(end)[row]))
        return jax.lax.scan(one,None,times)[1]
    for i in range(0,2000,100):
        rr,tt=repeat(j.arange(i,i+100))
        np.testing.assert_array_equal(r[i:i+100],rr)
        np.testing.assert_array_equal(t[i:i+100],tt)
    assert r.shape==t.shape==(2000,64) and ((t>=0)&(t<end[r])).all()
    return r,t

def draws(s,x,info,fn):
    from prefix_world import key
    from reward_fit import model
    ix=info['eligible']
    result=np.empty((len(ix),2,2,32,2),np.float32)
    params={m:model(80,s,m) for m in METHODS}
    for i in range(0,len(ix),32):
        guard()
        j=ix[np.minimum(i+np.arange(32),len(ix)-1)]
        n=min(32,len(ix)-i)
        for phase in (0,1):
            l=(info['first'][j]-1+phase).astype('i')
            visible=np.arange(1500)<l[:,None]
            a=np.where(visible[:,:,None],x[j],0)
            assert not a[~visible].any() and np.all(a[:,:,-1].sum(1)==phase)
            for k,m in enumerate(METHODS):
                y=fn[m](params[m],a,l,key(ES,i))
                result[i:i+n,phase,k]=np.asarray(y)[:n,:,:2]
    return result

def validate(path,expected):
    with np.load(path) as f:
        assert set(f.files)==set(expected)|{'draws'}
        for field,v in expected.items():np.testing.assert_array_equal(f[field],v)
        z=f['draws']
    assert z.shape==(580,2,2,32,2) and np.isfinite(z).all()
    return np.square(z.mean(axis=3,dtype=float)-expected['goal'][:,None,None,:]).mean(-1)

def exposure(info):
    r=info['row'];t=info['query']
    hits=info['hit'].cumsum(1)[r,t]
    immediate=(t==info['first'][r])
    np.testing.assert_array_equal(hits>0,t>=info['first'][r])
    assert np.all(hits[immediate]==1)
    summary=[]
    for a,b in [(0,500),(500,1000),(1000,1500),(1500,2000),(0,2000)]:
        part=hits[a:b]
        now=immediate[a:b]
        row=dict(start=a+1,end=b,total=part.size,any=float((part>0).mean()),single=float((part==1).mean()))
        for name,mask in [('none',part==0),('one',part==1),('many',part>=2),('first',now)]:
            row[name]=int(mask.sum())
            row[name+'_maps']=len(np.unique(r[a:b][mask]))
        assert row['none']+row['one']+row['many']==row['total']
        summary.append(row)
    return summary

def estimates(loss):
    gap=loss[:,:,:,1]-loss[:,:,:,0]
    m=gap[2]-gap[:2].mean(0)
    f=loss[2,:,1,1]-loss[:2,:,1,1].mean(0)
    a=np.column_stack((m[:,0],m[:,1],m[:,1]-m[:,0],f))
    rng=np.random.default_rng(BS)
    bs=np.concatenate([a[rng.integers(len(a),size=(250,len(a)))].mean(1) for _ in range(40)])
    return dict(n=len(a),mean=a.mean(0).tolist(),bounds=np.quantile(bs,[.025,.975],axis=0).T.tolist())

def verdict(stats):
    b=stats['bounds']
    if stats['n']<100:return 'distinction on hold'
    if stats['mean'][1]>=.02 and min(v[0] for v in b[1:])>0:return 'update gap also observed in training history'
    if b[1][1]<.02:return 'claim of a large relative gap in training history stopped'
    return 'distinction on hold'

def finish(loss,exp,paths):
    stats=estimates(loss)
    decision=verdict(stats)
    diff={k:exp[2][-1][k]-np.mean([a[-1][k] for a in exp[:2]]) for k in ('any','single')}
    flag=min(diff.values())<=-.05
    expl='large under-exposure candidate' if flag else '5%p-or-more under-exposure criterion not satisfied'
    lines=['# E278 · DarkPoint estimate difference just after the first success in training history','',f'**{decision}**','',
      'Offline diagnostic. [Sampling restoration](E278/sampling.md) · [Verification](E278/check.json) · [Design](E278/registered.md)','',
      'Of the 648 training maps, the 580 with a valid query after the first success. [ground-truth reference] Squared distance/2 between actual goal xy/1.5 and the sample center. Smaller is more accurate.','',
      '|Method|Seed|Just before|Just after|After−before|','|---|---|---|---|---|']
    entries=[]
    for i,s in enumerate(SEEDS):
        for k,m in enumerate(METHODS):
            pre,post=loss[i,:,:,k].mean(0)
            lines.append(f'|{m}|{s}|{pre:.6f}|{post:.6f}|{post-pre:+.6f}|')
            rows=[{'phase':t,'train_prefix/goal_mse':float(v)} for t,v in enumerate((pre,post))]
            cfg,_=package('E278','Training first success','Gaussian',m,s,rows,K=20,H=75,history='retained to first hit',
                eval_seed=ES,train_tasks=648,eligible=580)
            cfg['config'].update(comparison_suite='training_hit',comparison_variable='estimator_seed',training_budget='frozen E123, no updates')
            entries.append((cfg,rows))
    lines+=['','|Contrast|Mean|Map 95% interval|','|---|---|---|']
    for name,x,(l,h) in zip(('M just before','M just after','ΔM','F just after'),stats['mean'],stats['bounds']):
        lines.append(f'|{name}|{x:+.6f}|[{l:+.6f}, {h:+.6f}]|')
    desc=(f"The auxiliary verdict of the sampling restoration is {expl}. Relative to 44 − (mean of 42·43), difference in the share with at least 1 success {diff['any']*100:+.3f}%p, "
          f"exactly 1 {diff['single']*100:+.3f}%p. Match with the batch logs of the time [unverified].")
    lines+=['',desc,'',PLAN.read_text().split('## Data and execution')[1].split('## Publication')[0]]
    table=['# E278 · Training query sampling restoration','',desc,'','Each cell is query count / number of distinct maps. The last column is the case where the first-success transition is the transition just before the query. It is included in histories with exactly one success. FM and Gaussian with the same seed draw the same queries.','',
           '|Seed|Update|Queries|0 successes|1 success|2+ successes|Just after first success|','|---|---|---|---|---|---|---|']
    for s,blocks in zip(SEEDS,exp):
        for row in blocks:
            cells=[str(row[k])+' / '+str(row[k+'_maps']) for k in ('none','one','many','first')]
            table.append(f"|{s}|{row['start']}–{row['end']}|{row['total']}|"+'|'.join(cells)+'|')
    (D/'sampling.md').write_text('\n'.join(table)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',stats=stats,exposure=exp,exposure_diff=diff,flag=bool(flag),verdict=decision)
    report('E278',lines,decision,paths,lambda:entries)
    log(decision)

def pipeline():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(True)
        x,common=data()
        paths=[];loss=[];exp=[];fn=None
        for s in SEEDS:
            guard()
            r,t=sampling(s,common['end'])
            info=dict(**common,row=r,query=t,seed=s,methods=np.asarray(METHODS))
            path=raw(278,s,'Train','paired')
            if not path.exists():
                if fn is None:fn=prev.prepare_estimators()
                z=draws(s,x,common,fn)
                temp=D/(path.name+'.part.npz')
                write(temp,**info,draws=z)
                validate(temp,info)
                temp.replace(path)
            loss.append(validate(path,info))
            exp.append(exposure(info))
            paths.append(path)
            log(f's{s} {len(paths)}/3 samples and queries verified')
        guard(True)
        if (D/'check.json').exists():
            assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths}
        else:finish(np.stack(loss),exp,paths)
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=180,check=True)
        except Exception:traceback.print_exc()
        guard(True)
        from finalize import finalize
        finalize('E278','E278')
        log('publication complete')

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        assert not paused(D) and not list((ROOT/'raw').glob('E278-*.npz'))
        metadata=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**metadata)
    elif arg=='sync':
        from length_finish import publish,pending
        publish([e for e in read(D/'entries.json') if pending(e)])
    elif arg=='pipeline':pipeline()
    else:raise ValueError(arg)
