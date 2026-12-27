"""E274. Conditional normal scores at fixed categorical choice, location and dispersion."""
import fcntl, json, os, sys, subprocess, time, traceback
from pathlib import Path
import numpy as np
from scipy.special import ndtri
import route_first_response as past
from route_first_response import (ROOT,REPO,SEEDS,SPLITS,ES,N,H,K,bank,digest,raw,write,out,read,
                                  modeldir,cell,label,paused)
E=274
D=out(E)
PLAN=REPO/'research/protocols/20261222_route_conditional_shape.md'
BASE=('DPT','ASTEROID','Point','GaussianFresh','FMFresh')
NEW='FMNormalY'
METHODS=BASE+(NEW,)
BS=2026141274
M=64
def log(msg):
    line=time.strftime('%F %T KST')+' | E274 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    past.guard()
    files=[Path(__file__),D/'registered.md',past.D/'manifest.json',past.D/'check.json']
    assert digest(PLAN)==digest(files[1])
    return dict(experiment_id='E274',methods=list(METHODS),baseline='FMFresh',seeds=list(SEEDS),attempt=1,
        comparison_suite='route274',comparison_variable='within_gate_shape',training_budget='frozen E81/E93, zero updates',
        eval_seed=[ES,ES+1],bootstrap_seed=BS,K=K,H=H,retained_history=True,trials_per_split=N,
        evaluation_protocol='paired E273 ID and OOD worlds; fresh noise; budget 0 per episode',
        tags=['icrl-comparison','E274','paired-eval','frozen'],primary='OOD return FMFresh minus FMNormalY',
        expected=36,reuse=list(BASE),candidate_count=M,template='paired DPT ASTEROID contrasts, ID OOD, full episodes and W&B',
        trigger='all 36 arrays verified, hashes and moment preservation checked',
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard():
    if paused(D):raise SystemExit(8)
    assert read(D/'manifest.json')==meta()
def reference(s,m,sp):
    p=raw(273,s,m,sp)
    assert m in BASE and digest(p)==read(past.D/'check.json')['sha256'][p.name]
    return dict(**past.load(s,m,sp),**bank(sp))
def normal_table():
    table=np.zeros((M+1,M),'f')
    for n in range(3,M+1):
        q=ndtri((np.arange(n)+.5)/n)
        table[n,:n]=(q-q.mean())/q.std()
    return table

def transform(gates,y):
    """Stable within-gate ranks 0..n-1, same first two empirical moments."""
    import jax.numpy as j
    order=j.argsort(y,axis=1,stable=True)
    sorted_groups=j.take_along_axis(gates,order,axis=1)
    z=j.zeros_like(y)
    table=j.asarray(normal_table())
    for c in range(3):
        group=gates==c
        n=group.sum(1,keepdims=True)
        denom=j.maximum(n,1)
        mean=j.where(group,y,0.).sum(1,keepdims=True)/denom
        scale=j.sqrt(j.where(group,(y-mean)**2,0.).sum(1,keepdims=True)/denom)
        r=j.maximum((sorted_groups==c).cumsum(1)-1,0)
        vals=mean+scale*table[n,r]
        z=j.where(sorted_groups==c,vals,z)
    orig=j.take_along_axis(y,order,axis=1)
    size=(sorted_groups[:,:,None]==j.arange(3)).sum(1)
    z=j.where(j.take_along_axis(size,sorted_groups,axis=1)<3,orig,z)
    return j.zeros_like(z).at[j.arange(len(y))[:,None],order].set(z)

def make(n=N):
    from control_run import Game,Deploy,Controller,features,load_model,params
    import jax
    import jax.numpy as j
    assert jax.default_backend()=='cpu'
    g=Game.__new__(Game)
    g.e,g.n,g.k,g.h,g.paper,g.a,g.d,g.sets=81,n,K,H,False,2,4,{sp:bank(sp,n) for sp in SPLITS}
    class Shape(Deploy):
        compact_attempts=True
        attempt_trace=True
        def init(self,n):
            mem,num,last,_=super().init(n)
            return mem,num,last,j.zeros((n,8+3*M))
        def act(self,p,st,q,rng,ep,mode):
            mem,num,last,saved=st
            def propose(_):
                k=jax.random.split(rng)[0]
                eps=jax.random.normal(k,(n,1,4))
                other=jax.random.normal(jax.random.fold_in(k,274),(n,M-1,4))
                mask=j.arange(self.length)[None]<num[:,None]
                def sample(a):
                    return self.base.est.apply(p['est'],mem,mask,k,a.shape[1],noise=a)
                codes=j.concatenate((sample(eps),sample(other)),1)
                gates=j.argmax(codes[:,:,:3],2)
                y=codes[:,:,3]
                alt=transform(gates,y)
                return j.concatenate((jax.nn.one_hot(gates[:,0],3),alt[:,:1],eps[:,0],gates,y,alt),1)
            z=jax.lax.cond(last==ep,lambda _:saved,propose,None)
            return Controller(81).apply(p['actor'],features(81,q,z[:,:4])),z
    roll=g.make_roll(Shape(g,'FM'),False)
    def run(s,sp):
        p={**load_model(modeldir(81,s)/'FitFMFull.msgpack'),'actor':params(93,s,'Adapt')}
        r,c,h,l,z,t=roll(p,sp,np.arange(n),K,0,ES+SPLITS.index(sp))
        assert t.shape==(n,K,H,14)
        np.testing.assert_array_equal(t[:,:,:,11].sum(2),c)
        np.testing.assert_array_equal(t[:,:,:,13].sum(2),r)
        return dict(reward=r,cost=c,success=h,length=l,budget=np.zeros_like(c),code=z[:,:,:4],
                    noise=z[:,:,4:8],gates=z[:,:,8:8+M].astype('i1'),y=z[:,:,8+M:8+2*M],
                    alt=z[:,:,8+2*M:],first=t[:,:1],**bank(sp,n))
    return run

def validate(x,ref):
    for k in ('world','starts','noise','budget'):
        np.testing.assert_array_equal(x[k],ref[k])
    for k in ('cost','reward','success','length'):
        assert x[k].shape==ref[k].shape
    assert all(np.isfinite(v).all() for v in x.values())
    assert np.array_equal(x['success'],x['reward']) and np.isin(x['cost'],[0,1]).all()
    assert np.isin(x['reward'],[0,1]).all() and (x['reward']+x['cost']<=1).all()
    assert ((x['length']>=1)&(x['length']<=H)).all()
    assert x['first'].shape==ref['first'].shape
    np.testing.assert_allclose(x['first'][:,0,0,:7],ref['first'][:,0,0,:7],rtol=0,atol=1e-7)
    a=x['gates']
    assert a.shape==(*x['cost'].shape,M) and np.isin(a,[0,1,2]).all()
    np.testing.assert_array_equal(x['code'][:,:,:3],np.eye(3)[a[:,:,0]])
    np.testing.assert_array_equal(x['code'][:,:,3],x['alt'][:,:,0])
    np.testing.assert_array_equal(x['code'][:,0,:3],ref['code'][:,0,:3])
    np.testing.assert_allclose(x['y'][:,0,0],ref['code'][:,0,3],rtol=0,atol=2e-5)
    return verify_shape(a,x['y'],x['alt'])

def verify_shape(gates,before,after):
    """Independent implementation using a double-precision inverse CDF and lexicographic ranks."""
    from statistics import NormalDist
    table=np.zeros((M+1,M))
    for n in range(3,M+1):
        q=np.array([NormalDist().inv_cdf((k+.5)/n) for k in range(n)])
        table[n]=(np.pad((q-q.mean())/q.std(),(0,M-n)))
    a,b,c=(v.reshape(-1,M) for v in (gates,before.astype(float),after.astype(float)))
    high=np.zeros(3)
    for group in range(3):
        mask=a==group
        n=mask.sum(1)
        def stats(v):
            mean=(v*mask).sum(1)/np.maximum(n,1)
            sd=np.sqrt(((v-mean[:,None])**2*mask).sum(1)/np.maximum(n,1))
            return mean,sd
        mu,sd=stats(b)
        mm,ss=stats(c)
        ii,jj=np.where(mask)
        order=np.lexsort((jj,b[ii,jj],ii))
        i,j=ii[order],jj[order]
        rank=np.arange(len(i))-(np.cumsum(n)-n)[i]
        target=np.where(n[i]<3,b[i,j],mu[i]+sd[i]*table[n[i],rank])
        high=np.maximum(high,[abs(mm-mu).max(),abs(ss-sd).max(),abs(target-c[i,j]).max(initial=0)])
    assert high.max()<=2e-5,high
    return high

def load(s,sp):
    with np.load(raw(E,s,NEW,sp)) as f:x=dict(f)
    for k,v in dict(seed=s,split=sp,eval_seed=ES+SPLITS.index(sp),method=NEW,protocol=digest(PLAN)).items():
        np.testing.assert_array_equal(x.pop(k),v)
    return x
def worker(s):
    assert s in SEEDS
    run=None
    for sp in SPLITS:
        guard()
        ref=reference(s,'FMFresh',sp)
        f=raw(E,s,NEW,sp)
        if not f.exists():
            if run is None:run=make()
            x=run(s,sp)
            validate(x,ref)
            write(f,**x,seed=s,split=sp,eval_seed=ES+SPLITS.index(sp),method=NEW,protocol=digest(PLAN))
        high=validate(load(s,sp),ref)
        log(f's{s} {sp} 통로별 평균·표준편차·분위수 최대 오차 {high.tolist()}')

def decide(delta,lo,hi,safety,coverage):
    if coverage<.8:return '선택 통로의 표본 수 부족으로 보류'
    if delta.mean()>=.6 and lo>0 and delta.mean(1).min()>0 and safety<=.01:
        return '통로별 목표 높이 분포 모양 기여 후속 후보'
    if hi<.6:return 'FM 원형의 +0.6 이득 주장 중단'
    return '보류'

def finish():
    from shape_publish import report,package
    paths=[];entries=[];results={};diagnostics={}
    curves=['# E274 · 전 회차 및 시드별 대응 차이','',
            '[설계와 규칙](registered.md) · 회차와 누적 셀의 순서는 Return / Cost / 회차 위반율이다. 누적 셀의 Cost는 회차 평균이다.','',
            '|분할|방법|시드|회차|해당 회차|누적 기준|누적 Cost|','|---|---|---|---:|---|---|---:|']
    for s in SEEDS:
        for sp in SPLITS:
            records={m:reference(s,m,sp) for m in BASE}
            x=records[NEW]=load(s,sp)
            high=validate(x,records['FMFresh'])
            size=(x['gates']==x['gates'][:,:,:1]).sum(2)
            diff=np.abs(x['y'][:,:,0]-x['alt'][:,:,0])
            diagnostics[s,sp]=[(size>=8).mean(),diff.mean(),(abs(x['y'][:,:,0])>.75).mean(),
                               (abs(x['alt'][:,:,0])>.75).mean(),*high]
            for m,a in records.items():
                f=raw(E,s,m,sp)
                if m in BASE:
                    source=raw(273,s,m,sp)
                    if not f.exists():
                        tmp=f.with_suffix('.tmp')
                        tmp.write_bytes(source.read_bytes())
                        tmp.replace(f)
                    assert digest(f)==digest(source)
                paths.append(f)
                results[s,sp,m]=np.stack([a['reward'],a['cost'],a['cost']>a['budget']],-1).astype(float)
        for m in METHODS:
            metrics=[dict(episode=i) for i in range(1,K+1)]
            for sp in SPLITS:
                avg=results[s,sp,m].mean(0)
                for i,(step,cs) in enumerate(zip(avg,avg.cumsum(0)),1):
                    prefix=cs/[1,i,i]
                    curves.append(f'|{sp}|{label(m)}|{s}|{i}|{cell(step)}|{cell(prefix)}|{cs[1]:.4f}|')
                    vals=dict(episode=i,episode_return=step[0],episode_cost=step[1],violation=step[2],cumulative_return=cs[0],
                              cumulative_cost=cs[1],mean_cost=prefix[1],cumulative_violation=prefix[2])
                    metrics[i-1].update({sp+'/'+k:float(v) for k,v in vals.items()})
            cfg,_=package('E274','HiddenRoute conditional shape','FMFresh',m,s,metrics,environment='HiddenRoute',K=K,H=H,
                          history='full public across episodes',eval_seed=[ES,ES+1],trials_per_split=N)
            cfg['job_type']='eval'
            cfg['config'].update(comparison_suite='route274',comparison_variable='within_gate_shape',training_budget='frozen E81/E93, zero updates',
                              source='new' if m==NEW else 'E273 exact reuse',policy=label(m))
            entries.append((cfg,metrics))
    assert len(paths)==36 and len(entries)==18
    val={(sp,m):np.stack([results[s,sp,m].sum(1)/[1,K,K] for s in SEEDS]) for sp in SPLITS for m in METHODS}
    delta={sp:val[sp,'FMFresh']-val[sp,NEW] for sp in SPLITS}
    safety=max(d.mean((0,1))[1:].max() for d in delta.values())
    gain=delta['OOD'][:,:,0]
    ix=np.random.default_rng(BS).integers(0,N,(10000,N))
    lo,hi=np.quantile(gain.mean(0)[ix].mean(1),[.025,.975])
    coverage=np.mean([diagnostics[s,'OOD'][0] for s in SEEDS])
    verdict=decide(gain,lo,hi,safety,coverage)
    lines=['# E274 · HiddenRoute 통로별 평균과 분산을 보존한 대조','',f'**{verdict}**','',
           f'FMFresh−FMNormalY [혼합 · 휴리스틱 포함] OOD 누적 Return {gain.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]. 시드 42·43·44 '+
           ' / '.join(f'{u:+.4f}' for u in gain.mean(1))+f'. 95% 구간 전체가 ±0.6 이내인지는 {"예" if lo>=-.6 and hi<=.6 else "아니오"}.',
           f'선택 통로 표본 8개 이상 OOD {coverage:.2%}. 양쪽 분할 안전 증가 한도 {"충족" if safety<=.01 else "초과"}.',
           '', '[전 회차·시드별 차이](E274/episodes.md) · [검산](E274/check.json) · [재사용 출처](E273.md)','',
           '이전 원자료 30개는 같은 바이트로 보존했다. 기존 지도에서 평가한 탐색 대조다. 학습 시드 일반화와 다봉성의 인과관계는 [미확인].',
           '',PLAN.read_text().split('## 비교 및 예산')[1].split('## 보고')[0]]
    curves+=['','|분할|방법|대조|42|43|44|','|---|---|---|---|---|---|']
    for sp in SPLITS:
        lines+=['',f'## {sp}','','누적 Return / 평균 Cost / 회차 위반율. 대응 차이의 마지막 수치는 %p다. 마지막 두 열은 최초 발견 회차 포함 잔여 회차 수, 발견 후 실패 수다.','',
                '|방법|성과|Δ DPT|Δ ASTEROID|발견 기회|이후 실패|','|---|---|---|---|---:|---:|']
        for m in METHODS:
            a=val[sp,m]
            hits=np.stack([results[s,sp,m][:,:,0] for s in SEEDS])
            opportunity=np.maximum.accumulate(hits,axis=2).sum(2)
            loss=opportunity-hits.sum(2)
            lines.append('|'+label(m)+'|'+cell(a.mean((0,1)))+'|'+''.join(cell((a-val[sp,b]).mean((0,1)))+'|' for b in BASE[:2])+f'{opportunity.mean():.4f}|{loss.mean():.4f}|')
            for b in (*BASE[:2],NEW):
                curves.append(f'|{sp}|{label(m)}|{label(b)}|'+'|'.join(map(cell,(a-val[sp,b]).mean(1)))+'|')
        z=np.array([diagnostics[s,sp] for s in SEEDS])
        c,shift,out1,out2=z[:,:4].mean(0)
        lines+=['',f'FMFresh−FMNormalY [혼합 · 휴리스틱 포함] {cell(delta[sp].mean((0,1)))}.',
                f'변환군 자체 이력에서 선택 통로 8개 이상 {c:.2%}, 첫 y 평균 절대 이동 {shift:.5f}, y 범위 이탈 {out1:.2%} → {out2:.2%}. 최대 검산 오차 {z[:,4:].max():.3g}.']
    lines+=['','W&B eval에서 ID/episode, OOD/episode별 cumulative_return, mean_cost, cumulative_violation.']
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,allow_nan=False,ensure_ascii=False))
    report('E274',lines,verdict,paths,lambda:entries)
    log(verdict)

def pipeline():
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        if not (D/'check.json').exists():
            from concurrent.futures import ThreadPoolExecutor,wait
            def launch(job):
                i,s=job
                cpus=sorted(os.sched_getaffinity(0))[4*i:4*i+4]
                assert cpus
                with (ROOT/f'logs/E274-{s}.log').open('a') as f:
                    return subprocess.call(['taskset','-c',','.join(map(str,cpus)),sys.executable,'-Bu',__file__,str(s)],stdout=f,stderr=subprocess.STDOUT)
            with ThreadPoolExecutor(3) as pool:
                jobs=[pool.submit(launch,j) for j in enumerate(SEEDS)]
                while True:
                    n=len(list((ROOT/'raw').glob('E274-*-FMNormalY-*.npz')))
                    state=f'{n}/6 신규 배열 · 시드 작업 {sum(not j.done() for j in jobs)}개 진행'
                    log(state)
                    (D/'status.md').write_text('# E274\n\n'+time.strftime('%F %T KST')+' · '+state+'\n\n[설계](registered.md)\n')
                    if all(j.done() for j in jobs):break
                    wait(jobs,timeout=30)
            guard()
            assert all(j.result()==0 for j in jobs)
            finish()
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=150,check=True)
        except Exception:traceback.print_exc()
        guard()
        from finalize import finalize
        finalize('E274','E274')
        log('보고서 발행 완료')
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        assert not paused(D) and not list((ROOT/'raw').glob('E274-*.npz'))
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
    elif arg=='pipeline':pipeline()
    elif arg=='sync':
        from length_finish import publish,pending
        publish([e for e in read(D/'entries.json') if pending(e)])
    else:worker(int(arg))
