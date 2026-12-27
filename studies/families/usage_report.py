"""Validate each saved world and build paired evaluation reports and W&B jobs."""
import numpy as np
import sys
from functools import lru_cache
from itertools import product
from usage_spec import *
from shape_publish import package,report
from results import curves
from commit_report import metrics

@lru_cache(None)
def read(e,s,m,sp):
    parent=src(e,m)
    _,k,h,es,_=SET[e]
    if parent!=e:
        a=ref(e,s,m,sp)
    else:
        with np.load(raw(e,s,m,sp)) as f:a=dict(f)
        assert str(a['protocol'])==digest(PLAN)
    assert int(a['seed'])==s and str(a['split'])==sp and int(a['eval_seed'])==es and str(a['method'])==m
    if m!='DPTFull':
        base=read(e,s,'DPTFull',sp)
        for key in ('world','starts')+(('budget',) if e==116 else ()):np.testing.assert_array_equal(a[key],base[key])
    r=a['reward']
    assert r.shape==(256,k) and a['success'].shape==r.shape and np.isfinite(r).all()
    assert (a['length']>0).all() and (a['length']<=h).all()
    if e==116:
        assert np.array_equal(r,a['success']) and np.isin(a['cost'],[0,1]).all()
        assert np.all(a['budget']==0) and np.all(a['cost']+r<=1)
        assert (a['length'][(r+a['cost'])==0]==h).all()
        if parent==e:
            z=a['z']
            assert z.shape==(256,k,4) and np.isfinite(z).all() and np.isfinite(a['donor']).all()
            assert np.array_equal(a['distance']<.115,r) and np.all(a['passed']>=r)
            if m.startswith(('Project','Both','Random')):
                assert np.isin(z[:,:,:3],[0,1]).all() and (z[:,:,:3].sum(-1)==1).all()
            if m.startswith(('Swap','Both')):
                donor=read(e,s,m.replace('Swap','Raw').replace('Both','Project'),sp)
                expected=donor['donor'].copy()
                if m.startswith('Both'):expected[:,:,:3]=np.eye(3)[expected[:,:,:3].argmax(-1)]
                np.testing.assert_allclose(z,expected,atol=1.e-5)
                np.testing.assert_array_equal(r[:,0],donor['reward'][:,0])
                np.testing.assert_array_equal(a['cost'][:,0],donor['cost'][:,0])
    else:
        assert np.array_equal(a['progress']==10,a['success']) and np.isin(a['progress'],np.arange(11)).all()
        if parent==e:
            slots=a['slots'].reshape(256,k,h)
            assert (slots[:,:,0]==0).all() and np.isin(np.diff(slots,axis=-1),[0,1]).all()
            assert np.isin(a['progress']-slots[:,:,-1],[0,1]).all()
            for key in ('current','shift'):assert np.isfinite(a[key]).all()
    return a

def jobs(e,partial=False):
    title,k,h,es,base=SET[e]
    for s,m in product(SEEDS,methods(e)):
        if partial and any(not raw(src(e,m),s,m,sp).exists() for sp in SPLITS):continue
        rows=[{} for _ in range(k)]
        for sp in SPLITS:
            a=read(e,s,m,sp)
            cv=curves(metrics(a))
            if e==117:cv['mean_goals']=a['progress'].mean(0)
            elif m in NEW[e]:
                cv['pass_rate']=100*a['passed'].mean(0)
                cv['gate_accuracy']=100*(a['z'][:,:,:3].argmax(-1)==a['world'][:,0,None]).mean(0)
                cv['timeout_rate']=100*(a['cost']+a['reward']==0).mean(0)
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+v:float(t[i]) for v,t in cv.items()})
        tag=f'E{e}'
        meta,_=package(tag,title+' context usage',base,m,s,rows,environment=title,evaluation_protocol=PLAN.name,
            protocol_sha=digest(PLAN),eval_seed=es,K=k,H=h,trials_per_split=256,retained_history=True,
            required_baselines=['DPT','ASTEROID'],context_length=k*h,source_experiment=f'E{src(e,m)}',
            reused=src(e,m)!=e)
        meta['job_type']='eval'
        meta['config'].update(comparison_suite='Usage-'+tag,comparison_variable='code_intervention',training_budget='frozen, 0 updates')
        meta['tags']+=['full-history','code-intervention']
        if partial and (ROOT/'reports/wandb'/(meta['id']+'.json')).exists():continue
        yield meta,rows

def interval(x,e,block=1):
    rng=np.random.default_rng(2026122500+e)
    z=x.reshape(3,-1,block).mean(2)
    n=z.shape[1]
    ix=rng.integers(0,n,(4000,n))
    draw=z[rng.integers(0,3,(4000,3,1)),ix[:,None,:]]
    return np.quantile(draw.mean((1,2)),[.025,.975])

def fmt(x,e):
    lo,hi=interval(x,e)
    return f'{x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] · 시드별 '+', '.join(f'{v:+.4f}' for v in x.mean(1))

def build(e):
    guard(e)
    task,k,h,es,_=SET[e]
    tag=f'E{e}'
    flag=e==116
    intro=f'학습 시드 42·43·44, 평가 {es}, ID 및 OOD 각 256과제, K={k}, H={h}, 회차 간 전체 공개 이력 유지. 신규 학습 0. '
    intro+='매회 예산 0 복원. 충돌 비용 1. ID 이동 배율 0.9–1.1, OOD 0.68–0.86.' if flag else '비용과 위반율 미정의. OOD는 원판 내 외곽 고리다.'
    fields='평균 비용|위반율 %' if flag else '평균 순차 도달 수|완주율 %'
    lines=[f'# {tag} · {task} · '+('통로 투영과 이력 교환' if flag else '추정 목표 선택'),'',intro,'',
        f'[모든 회차와 시드]({tag}/episodes.md) · [대응 비교]({tag}/paired.md) · [추가 진단]({tag}/diagnostics.md) · [실행 전 보완]({tag}/extra.md) · [설계 검토](../checks/E116-117-design.md)','']
    lines+=['Raw는 E93의 같은 제어기 재생, Project는 표본의 통로 좌표만 one-hot화. Swap은 Raw, Both는 Project의 고정된 타 과제 이력에 수신자 난수를 적용했다. RandomGate는 자체 이력의 FM 목표 y와 균일 무작위 통로를 사용한다. TruthAdapt는 특권 참조다.' if flag else 'Current는 E113 추정열에서 현재 순번을 선택해 E114 TrainCurrent에 반복 입력한다. Shift는 다음 순번을 사용한다. All은 E114 TrainTruth에 전체 추정열을 주며 Zero는 TrainCurrent에 0을 준다. TrainTruth와 TrainCurrent 단독 행은 정답을 아는 특권 참조다.']
    lines+=['',f'|분할|방법|누적 Return|{fields}|1회 이상 성공 %|','|---|---|---:|---:|---:|---:|']
    ep=['# 전 회차',intro,'','|분할|방법|시드|회차|Return|누적 Return|비용|누적 비용|평균 비용|위반 %|누적 회차 위반 %|성공 %|누적 회차 성공 %|평균 도달 수|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    pairs=['# 대응 차이','',('누적 Return' if flag else '평균 도달 수')+' 차이, 95% 시드×과제 교차 재표집 4천회. 시드 순서는 42·43·44. 보조 분석 다중 비교 미보정.']
    diag=['# 진단','',intro]
    safe=True
    for sp in SPLITS:
        data={}
        diag+=['',f'## {sp}','']
        def arr(m,t):return np.stack([read(e,s,m,sp)[t] for s in SEEDS]).astype(float)
        for m in methods(e):
            r=arr(m,'reward')
            y=100*arr(m,'success')
            c=arr(m,'cost' if flag else 'progress')
            v=c*100 if flag else y
            data[m]=(r.sum(2) if flag else c.mean(2),r.sum(2),c.mean(2),v.mean(2))
            lines.append(f'|{sp}|{m}|{r.sum(2).mean():.4f}|{c.mean():.4f}|{v.mean():.3f}|{100*y.any(2).mean():.3f}|')
            for seed,ix in [('평균',slice(None)),*zip(SEEDS,range(3))]:
                for j in range(k):
                    t=slice(j+1)
                    cost=f'{c[ix,...,j].mean():.4f}|{c[ix,...,t].sum(-1).mean():.4f}|{c[ix,...,t].mean():.4f}|{v[ix,...,j].mean():.3f}|{v[ix,...,t].mean():.3f}' if flag else '—|—|—|—|—'
                    goals='—' if flag else f'{c[ix,...,j].mean():.4f}'
                    ep.append(f'|{sp}|{m}|{seed}|{j+1}|{r[ix,...,j].mean():.4f}|{r[ix,...,t].sum(-1).mean():.4f}|{cost}|{y[ix,...,j].mean():.3f}|{y[ix,...,t].mean():.3f}|{goals}|')
        def gap(a,b):return data[a][0]-data[b][0]
        if flag:
            world=arr('RawFM','world')
            same=world[0,:,0]==np.roll(world[0,:,0],1)
            assert np.array_equal(world,np.broadcast_to(world[:1],world.shape))
            main=gap('ProjectFM','BothFM')-gap('ProjectGaussian','BothGaussian')
            ff=gap('ProjectFM','ProjectGaussian')
            base=gap('RawFM','RawGaussian')
            label='(ProjectFM−BothFM)−(ProjectGaussian−BothGaussian) 누적 Return'
            diag+=[f'기증 통로 일치 {same.mean()*100:.2f}%, y 상관 {np.corrcoef(world[0,:,1],np.roll(world[0,:,1],1))[0,1]:.4f}. 주대조 일치 {main[:,same].mean():+.3f}, 불일치 {main[:,~same].mean():+.3f}.',
                   f'원래 격차 {base.mean():+.3f}, 투영 후 {ff.mean():+.3f}. 16행 블록 교차 구간 {interval(main,e,16).round(4).tolist()}.',
                   '', '|방법|통로 정답 %|최근접 거리|벽 통과 %|통과 후 종료 오차|시간 만료 %|발견 뒤 성공 %|','|---|---:|---:|---:|---:|---:|---:|']
            for m in NEW[e]:
                z=arr(m,'z')[...,:3]
                best=z.argmax(-1)
                dist=np.linalg.norm(z-np.eye(3)[best],axis=-1)
                correct=best==world[:,:,0,None]
                passed=arr(m,'passed').astype(bool)
                hit=arr(m,'success')
                after=hit.cumsum(-1)>hit
                timeout=1-hit-arr(m,'cost')
                diag.append(f'|{m}|{100*correct.mean():.2f}|{dist.mean():.3f}|{100*passed.mean():.2f}|{arr(m,"distance")[passed].mean():.4f}|{100*timeout.mean():.2f}|{100*hit[after].mean():.2f}|')
            diag+=['','### 사후 분해','해당 방법이 직접 만든 이력이다. 통과한 회차는 방법별로 다르다.','',
                   '|방법|목표 y 절대오차|범위 밖 %|통과한 회차의 y 절대오차|통과하면 성공한 비율 %|','|---|---:|---:|---:|---:|']
            for m in NEW[e]:
                z=arr(m,'z')[:,:,:,3]
                err=abs(z-world[:,:,1,None])
                passed=arr(m,'passed').astype(bool)
                y=arr(m,'success')
                diag.append(f'|{m}|{err.mean():.4f}|{100*(abs(z)>.75).mean():.2f}|{err[passed].mean():.4f}|{100*y[passed].mean():.2f}|')
            diag+=['','### 재생 확인','']
            for kind in KINDS[:2]:
                for key in ('reward','cost','length'):
                    a=arr('Raw'+kind,key)
                    b=arr('Adapt'+kind,key)
                    diag.append(f'- {kind} {key} 원자료와 다른 회차 {np.count_nonzero(a!=b)} / {a.size}')
                z=arr('Raw'+kind,'z')[:,:,0]
                t=arr('Project'+kind,'z')[:,:,0]
                np.testing.assert_allclose(z[...,3],t[...,3],atol=1e-5)
                assert np.array_equal(z[...,:3].argmax(-1),t[...,:3].argmax(-1))
            dc,dv=[(a-b).mean() for a,b in zip(data['ProjectFM'][2:],data['ProjectGaussian'][2:])]
            safe &= dc<=.5 and dv<=1
            diag.append(f'\n투영 FM−Gaussian 평균 비용 {dc:+.4f}, 위반율 {dv:+.3f}%p. 교환 전후 첫 회차 보상·비용 동일 확인. 2회차 이후 주대조 누계 {main.mean():+.4f}.')
            extra=[(a+t,b+t) for t in KINDS[:2] for a,b in [('Project','Raw'),('Raw','Swap'),('Project','Both')]]+[(a+'FM',a+'Gaussian') for a in ('Raw','Project','Both')]+[('ProjectFM','RandomGate')]
            aux=ff.mean()>=.6 and gap('ProjectFM','BothFM').mean()>0
        else:
            def pooled(name):
                return np.mean([gap('Current'+t,{'Full':t+('1' if t!='Point' else '')+'Full','Zero':'Zero'}.get(name,name+t)) for t in KINDS],axis=0)
            main=pooled('Shift')
            label='Current−Shift 3추정기 평균 도달 수'
            original=pooled('Full').mean()
            other=pooled('All').mean()
            if sp=='ID':safe=original>=-.3
            aux=original>=.3 and other>=.3 and sum(gap('Current'+t,'Shift'+t).mean()>0 for t in KINDS)>=2
            diag += [f'평균 Current−Full {original:+.4f}, Current−All {other:+.4f}, Current−Zero {pooled("Zero").mean():+.4f}, 특권 TrainCurrent−TrainTruth {gap("TrainCurrent","TrainTruth").mean():+.4f}. 두 선택 격차의 차이 {other-gap("TrainCurrent","TrainTruth").mean():+.4f}.',
                     '같은 방문 이력의 현재 순번 목표에 대한 거리 오차(m). Shift 행도 실제 필요한 목표와 비교한다. 도달 후 표본 제외, 순번별 방문 횟수 차이 존재.','',
                     '|방법|현재 추정 오차|한 칸 이동한 추정 오차|현재 추정 오차 순번 1~10|','|---|---:|---:|---|']
            for m in NEW[e]:
                if m=='Zero':continue
                slot=arr(m,'slots').astype(int)
                goal=arr(m,'world')[np.arange(3)[:,None,None],np.arange(256)[None,:,None],slot.clip(0,9)]
                err,shift=[np.linalg.norm(arr(m,f)*.195-goal,axis=-1) for f in ('current','shift')]
                by=' / '.join(f'{err[slot==t].mean():.3f}' if (slot==t).any() else '—' for t in range(10))
                diag.append(f'|{m}|{err[slot<10].mean():.4f}|{shift[slot<10].mean():.4f}|{by}|')
            extra=[('Current'+t,b) for t in KINDS for b in ('Shift'+t,'All'+t,t+('1' if t!='Point' else '')+'Full','Zero')]
        pairs+=['',f'## {sp}',f'주대조 {label} {fmt(main,e)}','']
        for seed,row in zip(SEEDS,main):
            rng=np.random.default_rng(2026122500+seed)
            q=np.quantile(row[rng.integers(0,len(row),(4000,len(row)))].mean(1),[.025,.975])
            pairs.append(f'- s{seed} 과제 구간 {q.round(4).tolist()}')
        for a,b in dict.fromkeys(extra+[(m,b) for m in methods(e) for b in OLD[:2] if m!=b]):
            dr,dc,dv=[(x-y).mean() for x,y in zip(data[a][1:],data[b][1:])]
            add=f'ΔCost {dc:+.4f}, Δ위반 {dv:+.3f}%p' if flag else f'Δ완주 {dv:+.3f}%p'
            pairs.append(f'- {a} − {b} · {fmt(gap(a,b),e)} · ΔReturn {dr:+.4f}, {add}')
        if sp=='OOD':
            lo,hi=interval(main,e)
            limit=.6 if flag else .3
            passed=main.mean()>=limit and lo>0 and (main.mean(1)>0).all() and aux
            verdict=('후속 후보' if safe else ('안전 보류' if flag else '보류')) if passed else ('실용 기각' if hi<limit else '보류')
            lines[3:3]=['',f'**원판정 {verdict}** · OOD {label} {fmt(main,e)}. 문턱 {limit}. 95% 시드·세계 교차 구간. 추가 성능 조건 {bool(aux)}, '+('안전' if flag else 'ID 유지')+f' 조건 {bool(safe)}. 기존 개발 과제 사후 재사용, 3시드 탐색적 결과.','']
    for name,text in [('episodes',ep),('paired',pairs),('diagnostics',diag)]:
        (out(e)/(name+'.md')).write_text('\n'.join(text)+'\n')
    lines+=['','W&B comparison_suite=Usage-'+tag+' · X축은 ID/episode, OOD/episode. cumulative_return, mean_success와 '+('mean_cost, cumulative_violation' if flag else 'mean_goals')+' 비교.']
    report(tag,lines,verdict,[raw(src(e,m),s,m,sp) for m,s,sp in product(methods(e),SEEDS,SPLITS)],lambda:jobs(e))
if __name__=='__main__':
    e=int(sys.argv[1])
    if sys.argv[2:]==['upload']:
        from e40_stream import main
        main(lambda:jobs(e,True))
    else:build(e)
