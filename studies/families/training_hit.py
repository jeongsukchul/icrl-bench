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
    if stats['n']<100:return '구분 보류'
    if stats['mean'][1]>=.02 and min(v[0] for v in b[1:])>0:return '훈련 이력에서도 갱신 격차 관측'
    if b[1][1]<.02:return '훈련 이력의 큰 상대 격차 주장 중단'
    return '구분 보류'

def finish(loss,exp,paths):
    stats=estimates(loss)
    decision=verdict(stats)
    diff={k:exp[2][-1][k]-np.mean([a[-1][k] for a in exp[:2]]) for k in ('any','single')}
    flag=min(diff.values())<=-.05
    expl='큰 노출 부족 후보' if flag else '5%p 이상 노출 부족 기준 미충족'
    lines=['# E278 · DarkPoint 훈련 이력에서 첫 성공 직후의 추정 차이','',f'**{decision}**','',
      '오프라인 진단. [표집 복원](E278/sampling.md) · [검산](E278/check.json) · [설계](E278/registered.md)','',
      '훈련 648개 지도 중 첫 성공 뒤 유효 질의가 있는 580개. [정답 참조] 실제 목표 xy/1.5와 표본 중심의 제곱거리/2. 작을수록 정확하다.','',
      '|방법|시드|직전|직후|직후−직전|','|---|---|---|---|---|']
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
    lines+=['','|대조|평균|지도 95% 구간|','|---|---|---|']
    for name,x,(l,h) in zip(('M 직전','M 직후','ΔM','F 직후'),stats['mean'],stats['bounds']):
        lines.append(f'|{name}|{x:+.6f}|[{l:+.6f}, {h:+.6f}]|')
    desc=(f"표집 복원의 보조 판정은 {expl}이다. 44 − (42·43 평균) 기준 성공 1회 이상 비율 차이 {diff['any']*100:+.3f}%p, "
          f"정확히 1회 {diff['single']*100:+.3f}%p. 당시 배치 로그와 일치 여부 [미확인].")
    lines+=['',desc,'',PLAN.read_text().split('## 자료와 실행')[1].split('## 발행')[0]]
    table=['# E278 · 훈련 질의 표집 복원','',desc,'','각 셀은 질의 수 / 서로 다른 지도 수. 마지막 열은 첫 성공 전이가 질의의 직전 전이인 경우다. 정확히 한 번 성공한 이력에 포함된다. 같은 시드 FM·Gaussian은 같은 질의를 뽑는다.','',
           '|시드|갱신|질의|성공 0|성공 1|성공 2 이상|첫 성공 직후|','|---|---|---|---|---|---|---|']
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
            log(f's{s} {len(paths)}/3 표본과 질의 검산')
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
        log('발행 완료')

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
