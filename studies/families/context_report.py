"""Verify E124 paired arrays and original criteria. No simulated behavior from estimates."""
from context_jobs import jobs,LINK
from context_spec import *
import json,sys
import numpy as np
from functools import lru_cache
from reward_transfer import PLAN as OLD
from shape_publish import report
D=out(E)
AST='ASTEROIDFull'
def fmt(xs):
    return '|'.join('—' if not np.isfinite(x) else f'{x:.4f}' for x in xs)
def path(e,s,v,h,sp):return raw(E,s,name(e,v,h),sp)

@lru_cache(None)
def get(e,s,v,h,sp):
    with np.load(path(e,s,v,h,sp)) as f:
        a=dict(f)
    assert a['protocol']==digest(PLAN) and a['eval_seed']==ES and a['method']==name(e,v,h)
    assert a['task']==e and a['seed']==s and a['split']==sp
    assert np.isfinite(a['oracle_error']).all() and a['oracle_error'].shape==(256,)
    for src in SOURCES:
        tag=src+'_'
        indices=a[tag+'index']
        reward=a[tag+'reward']
        assert reward.shape==(256,20)
        np.testing.assert_equal(indices,np.flatnonzero((reward>0).any(1)))
        y=a[tag+'goal']
        world=a[tag+'worlds'][indices]
        np.testing.assert_allclose(y,world[:,1:2] if e==81 else world[:,0,:]/1.5,atol=1e-6)
        np.testing.assert_array_equal(a[tag+'first_episode'],(reward[indices]>0).argmax(axis=1))
        cumulative=a[tag+'length'][indices].cumsum(1)
        for k,delta in [(1,0),(2,5)]:
            end=cumulative[np.arange(len(y)),np.minimum(a[tag+'first_episode']+delta,19)]
            np.testing.assert_array_equal(a[tag+'lengths'][:,k],end)
        assert np.all(a[tag+'lengths'][:,0]<a[tag+'lengths'][:,1])
        np.testing.assert_equal(a[tag+'valid_late'],a[tag+'first_episode']+5<20)
        for k in range(3):
            vals=a[tag+'stats'+str(k)]
            draws=a[tag+'draws'+str(k)]
            assert draws.shape==(len(y),2,32,y.shape[1]) and np.isfinite(vals).all()
            if k==0:np.testing.assert_array_equal(draws[:,0],draws[:,1])
            if k==1:np.testing.assert_allclose(vals,a[tag+'step2000'])
            if len(y):
                err=np.abs(draws-y[:,None,None,:]).mean((2,3))
                np.testing.assert_allclose(err,vals[:,:2],atol=2e-6)
                np.testing.assert_allclose(err[:,1]-err[:,0],vals[:,2],atol=2e-6)
                x=draws[0].astype(float)
                crps=err[0]-.5*np.abs(x[:,None]-x[:,:,None]).mean((1,2,3))
                np.testing.assert_allclose(crps,vals[0,3:5],atol=2e-6)
                np.testing.assert_allclose(draws[:,0].std(1).mean(-1),vals[:,5],atol=2e-6)
                np.testing.assert_allclose(np.abs(draws[:,0].mean(1)-y).mean(1),vals[:,6],atol=2e-6)
                if h=='MSE':assert vals[:,5].max()<1e-5
        if (v,h)!=('Full','Gaussian'):
            b=get(e,s,'Full','Gaussian',sp)
            for col in ('goal','index','worlds','reward','length','first_episode','lengths','prefix_hash','valid_late'):
                np.testing.assert_equal(a[tag+col],b[tag+col])
        if s!=42 or src!=SOURCES[0]:
            b=a if s==42 else get(e,42,'Full','Gaussian',sp)
            np.testing.assert_equal(a[tag+'worlds'],b[SOURCES[0]+'_worlds'])
    return a

def cell(e,s,v,h,sp,source=AST,phase=1,matched=False,step=None):
    a=get(e,s,v,h,sp)
    rows=a[source+('_step'+str(step) if step else '_stats'+str(phase))]
    if matched or phase==2:rows=rows[a[source+'_valid_late']]
    mu={k:x for k,x in zip(a['columns'],rows.mean(0))} if len(rows) else {}
    return len(rows),mu

def avg(e,v,h,sp,source=AST,phase=1,matched=False,step=None):
    cells=[cell(e,s,v,h,sp,source,phase,matched,step) for s in SEEDS]
    available=[u for n,u in cells if n]
    keys=('mae','mask_delta','crps','mu_mae','sd','coverage90','gate_acc','decoded_mean_mae')
    return [n for n,_ in cells],[np.mean([r[k] for r in available]) if available and k in available[0] else np.nan for k in keys]

def compare(e,a,b,sp,source=AST):
    w=np.random.default_rng(2026123124).multinomial(256,np.ones(256)/256,3000)
    diffs=[];sizes=[];boots=[]
    for s in SEEDS:
        left,right=[get(e,s,v,h,sp) for v,h in (a,b)]
        ix=left[source+'_index']
        diff=left[source+'_stats1'][:,0]-right[source+'_stats1'][:,0]
        sizes.append(len(ix))
        diffs.append(diff.mean() if len(ix) else np.nan)
        if len(ix):
            weights=w[:,ix]
            boots.append((weights@diff)/np.where(weights.sum(1),weights.sum(1),np.nan))
    ci=np.nanquantile(np.mean(boots,0),[.025,.975]) if boots else [np.nan]*2
    return sizes,np.array(diffs),ci

def decision():
    a=('Full','Gaussian'); b=('Scalar','Gaussian')
    sizes,ds,ci=compare(81,a,b,'OOD')
    x,y=[avg(81,*arm,'OOD')[1] for arm in (a,b)]
    ok=min(sizes)>=10 and ds.mean()>=.05 and np.all(ds>0) and x[2]>y[2] and x[6]-y[6]<=.05
    verdict='표현 후보' if ok else ('실용 개선 기각' if min(sizes)>=10 and ci[1]<.05 else '보류')
    text=(f"**원판정 {verdict}** · HiddenRoute OOD ASTEROIDFull, Full Gaussian−Scalar Gaussian 표본 MAE {ds.mean():+.4f} "
          f"[{ci[0]:+.4f}, {ci[1]:+.4f}]. 시드별 {', '.join(f'{x:+.4f}' for x in ds)}. "
          f"CRPS {x[2]:.4f} → {y[2]:.4f}, 통로 정확도 {x[6]:.2%} → {y[6]:.2%}.")
    return verdict,text

def diagnostics():
    lines=['# E124 · 성공 직전과 직후의 변화', '',
           '각 칸은 3개 학습 시드별 평균의 단순평균이다. 시드별 성공 이력이 없는 경우는 제외하고 n을 따로 적었다. 목표의 표본 MAE를 표시한다. 보상 가림은 첫 성공 회차 종료 이력의 성공 보상만 0으로 바꾼 결과다. 관측과 종료는 유지했다. Δ는 가림−직후다. 첫 성공 직전은 성공 전이 전체를 받기 전이다. CRPS도 낮을수록 좋다.',
           '', '사후 설명을 위해 가림 CRPS, 시드별 Δ와 함께 표시한다. 통로 정확도는 HiddenRoute에서만 계산한다. G는 같은 값을 반복하는 점 추정이므로 분포의 포함률은 평가하지 않는다.','']
    for e,sp,source in itertools.product(TASK,SPLITS,reversed(SOURCES)):
        lines.extend([f'## {TASK[e]} · {sp} · {source}', '',
          '|표현|방법|n (42/43/44)|직전|직후|가림|Δ|Δ42|Δ43|Δ44|직후 CRPS|가림 CRPS|통로 정확도|','|'+'---|'*13])
        for v,h in arms(e):
            n,after=avg(e,v,h,sp,source)
            pre=avg(e,v,h,sp,source,0)[1][0]
            by=[cell(e,s,v,h,sp,source)[1] for s in SEEDS]
            delta=[r.get('mask_delta',np.nan) for r in by]
            masked=lambda key:np.mean([r[key] for r in by if r]) if any(n) else np.nan
            row=[pre,after[0],masked('masked'),after[1],*delta,after[2],masked('masked_crps'),after[6]]
            lines.append(f"|{v}|{h}|{'/'.join(map(str,n))}|{fmt(row)}|")
        lines.append('')
    lines+=['## 최적화 기록','','마지막 100번 업데이트의 gradient clipping 비율이며 E123 재사용 모델은 해당 항목을 기록하지 않았다. 학습 손실의 단위가 달라 직접 비교하지 않는다.','',
            '|과제|표현|방법|42|43|44|','|'+'---|'*6]
    for e in TASK:
        for v,h in arms(e):
            rates=[json.loads(file(e,s,v,h).with_suffix('.json').read_text())['rows'][-1].get('train/clip_fraction',np.nan) for s in SEEDS]
            lines.append(f"|{TASK[e]}|{v}|{h}|{fmt(rates)}|")
    (D/'response.md').write_text('\n'.join(lines)+'\n')

def build():
    guard()
    verdict,main=decision()
    diagnostics()
    lines=['# E124 · Context의 표현과 학습 손실','',main,'',
           '평가 2026123124, 학습 42·43·44. 각 과제 ID·OOD 각 256세계, K20 H75, 회차 사이 공개 전이 전체 유지. 동결 ASTEROIDFull의 성공 이력을 주분석, DPTFull을 보조로 사용했다. 이력별 32표본, 시드별 평균 후 균등 가중했다. 표의 n은 성공 이력 수(시드 42/43/44)다. 빈 출처는 0점으로 대체하지 않았다. 추정기로 행동을 고르지 않았으므로 주행 성적은 없다.','',
           '첫 성공 회차 직후 목표의 표본 MAE와 CRPS는 낮을수록 좋다. Δ는 성공 보상을 0으로 지웠을 때의 MAE 증가량이다. 종료·위치가 남고 분포 밖 입력일 수 있다. 평균 MAE는 추정 표본 평균의 오차, SD는 퍼짐, 포함률은 정답 좌표가 경험적 중앙 90% 구간 안인 비율이다. 결정론 MSE는 같은 점을 반복한다. 통로는 샘플별 정확도, Mixed는 argmax다. z평균 복원은 Teacher 표본의 평균을 복원한 오류다.','',
           'Full은 통로 one-hot+y 또는 목표 xy+위험 8곳 xy. Goal은 목표만, Scalar는 통로 중심+y, Gain은 Full+배율, Two/Four는 저장된 첫 2/4개 위험을 포함한다. Teacher는 HiddenRoute의 BC latent 8, DarkPoint의 기존 latent 32에 학습 전용 복원기를 붙였다. A Full Gaussian, B Goal Gaussian, C Mixed(통로 또는 위험 좌표별 16구간 CE와 목표 NLL), D Beta05·Beta10, E Full FM, F Goal FM, G Full MSE.','',
           '[설계](E124/registered.md) · [성공 보상 대조](E124/response.md) · [시드와 시점](E124/seeds.md) · [5회 추적](E124/followup.md) · [대응 비교](E124/paired.md) · [학습과 복원](E124/training.md) · [사전 검토](../checks/E124-context-design.md)','']
    seedlines=['# 시드·이력별 지표','', '|과제|분할|이력|표현|방법|시드|시점|n|표본 MAE|Δ|CRPS|평균 MAE|SD|포함률|통로|z평균 복원|','|---|'*16]
    seedlines[-1]='|'+'---|'*16
    seedlines[1]='\n시점 0은 최초 성공 전이 직전, 1은 첫 성공 회차 종료, 2는 5회 뒤. Δ는 가림 MAE−원래 MAE.\n'
    follow=['# 첫 성공 뒤 5회가 남은 동일 집단','', '시점별 MAE. 5회 뒤에는 추가 성공 단서도 포함된다.','',
            '|과제|분할|이력|표현|방법|n|직전|직후|5회 뒤|','|'+'---|'*9]
    pairs=['# 첫 성공 직후 대응 차이','', '왼쪽−오른쪽 표본 MAE. 양수이면 오른쪽이 유리하다. 세 시드를 고정하고 동일 세계 단위로 3000회 재추출한 95% 구간이다. 출처 결측 시 관측된 시드만 사용하며 보조 대조 다중검정 미보정.','',
           '|과제|분할|이력|왼쪽|오른쪽|42|43|44|평균|하한|상한|','|'+'---|'*11]
    train=['# 학습 및 복원 진단','', '학습 분할, 시드별 표본 구성 동일. 각 추정기 배치 64, 2000회 업데이트. A/E 및 Full GMM4는 E123 재사용. 모든 중간 MAE는 OOD ASTEROIDFull에서 확인했고 모델 선택에 사용하지 않았다. 원본 z 복원은 모든 평가 세계에서 계산했다.','',
           '|과제|분할|시드|참 z 복원 MAE|판독기|','|'+'---|'*5]
    for e,sp,s in itertools.product(TASK,SPLITS,SEEDS):
        err=get(e,s,'Teacher','FM',sp)['oracle_error'].mean()
        train.append(f"|{TASK[e]}|{sp}|{s}|{err:.5f}|{'보류' if err>=.05 else '통과'}|")
    train+=['','|과제|표현|방법|시드|파라미터|500|1000|1500|2000|','|'+'---|'*9]
    for e in TASK:
        for v,h in arms(e):
            for s in SEEDS:
                p=file(e,s,v,h)
                meta=json.loads(p.with_suffix('.input.json').read_text())
                a=json.loads(file(e,s,'Full','Gaussian').with_suffix('.input.json').read_text())
                assert meta['sha256']==a['sha256'] and meta['targets']==DIMS[e][v]
                if v=='Full':assert meta['shared_init']==a['shared_init']
                for i in (500,1000,1500,2000):
                    fp=file(e,s,v,h,i); info=json.loads(fp.with_suffix('.json').read_text())
                    assert digest(fp)==info['sha'] and info['rows'][-1]['train/updates']==i
                    assert info['protocol']==digest(OLD if v=='Full' and h in HEADS else PLAN)
                steps=[cell(e,s,v,h,'OOD',step=k)[1].get('mae',np.nan) for k in (500,1000,1500,2000)]
                train.append(f"|{TASK[e]}|{v}|{h}|{s}|{meta['n_params']}|{fmt(steps)}|")
    for source,e,sp in itertools.product(reversed(SOURCES),TASK,SPLITS):
        lines+=[f'## {TASK[e]} · {sp} · {source}','',
                '|표현|방법|n|표본 MAE|Δ|CRPS|평균 MAE|SD|포함률|통로|z평균 복원|','|'+'---|'*11]
        for v,h in arms(e):
            n,a=avg(e,v,h,sp,source)
            if h=='MSE':a[5]=np.nan
            counts='/'.join(map(str,n))
            lines.append(f'|{v}|{h}|{counts}|{fmt(a)}|')
            for s,i in itertools.product(SEEDS,range(3)):
                size,r=cell(e,s,v,h,sp,source,i)
                metrics=fmt([r.get(k,np.nan) for k in ('mae','mask_delta','crps','mu_mae','sd','coverage90','gate_acc','decoded_mean_mae')])
                if h=='MSE':metrics='|'.join(metrics.split('|')[:5]+['—']+metrics.split('|')[6:])
                seedlines.append(f'|{TASK[e]}|{sp}|{source}|{v}|{h}|{s}|{i}|{size}|{metrics}|')
            track=[avg(e,v,h,sp,source,i,True) for i in range(3)]
            follow.append(f"|{TASK[e]}|{sp}|{source}|{v}|{h}|{'/'.join(map(str,track[0][0]))}|{fmt([x[1][0] for x in track])}|")
        lines.append('')
        contrasts=[(('Full','Gaussian'),b) for b in arms(e)[1:]]
        contrasts+=[((v,'Gaussian'),(v,'FM')) for v in DIMS[e] if v!='Full']
        for a,b in contrasts:
            _,ds,ci=compare(e,a,b,sp,source)
            pairs.append(f"|{TASK[e]}|{sp}|{source}|{' '.join(a)}|{' '.join(b)}|{fmt([*ds,np.nanmean(ds),*ci])}|")
    for tag,body in [('training',train),('seeds',seedlines),('paired',pairs),('followup',follow)]:
        (D/(tag+'.md')).write_text('\n'.join(body)+'\n')
    lines+=['W&B에서 config.experiment_id=E124, job_type=diagnostic, phase=1로 OOD/ASTEROIDFull/mae, mask_delta, crps를 비교한다. train의 train/updates와 train/loss는 방법별로 확인한다. E123에서 재사용한 세 Full 학습은 config.experiment_id=E123에서 확인한다.']
    paths=[path(e,s,v,h,sp) for e,s,sp in itertools.product(TASK,SEEDS,SPLITS) for v,h in arms(e)]
    assert len(set(paths))==228
    entries=list(jobs())
    assert len(entries)==219
    # Mark the registered decoder check in each affected table.
    parts=iter(lines)
    blocked={sp for sp in SPLITS if any(get(80,s,'Teacher','FM',sp)['oracle_error'].mean()>=.05 for s in SEEDS)}
    in_block=False
    for i,line in enumerate(parts):
        if line.startswith('## '):
            in_block=any(line.startswith(f'## DarkPoint · {sp} ·') for sp in blocked)
        if in_block and line.startswith('|Teacher|'):
            lines[i]=line.replace('|Teacher|','|Teacher (판독 보류)|',1)
    for tag in ('seeds','paired','followup','training'):
        fp=D/(tag+'.md')
        data=fp.read_text()
        if blocked:
            data=data.replace('\n','\n\nDarkPoint Teacher 조건은 참 z 복원 기준을 넘은 분할('+'·'.join(sorted(blocked))+')에서 판독 보류다.\n',1)
        fp.write_text(data)
    report('E124',lines,verdict,paths,lambda:entries)
    text=(D/'draft.md').read_text().replace('E124, train을 선택','E124, diagnostic 또는 train을 선택')
    for m,_ in entries:
        text=text.replace(f"[{m['name']}]",f"[{m['name']} · {m['job_type']}]",1)
    (D/'draft.md').write_text(text)
if __name__=='__main__':build()
