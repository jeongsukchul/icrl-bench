"""Paired E125 offline diagnostics, restricted to the registered contrasts."""
from vae_spec import *
import numpy as np
import json
from functools import lru_cache
from vae_jobs import jobs,LINK
from vae_fit import OLD
from shape_publish import report
AST='ASTEROIDFull'
def fmt(row):
    return '|'.join(f'{x:.4f}' if np.isfinite(x) else '—' for x in row)
def path(e,s,v,h,sp):return raw(E,s,name(e,v,h),sp)

@lru_cache(maxsize=256)
def read(e,s,v,h,sp):
    with np.load(path(e,s,v,h,sp)) as f:
        a=dict(f)
    assert a['protocol']==digest(PLAN) and a['eval_seed']==ES and a['method']==name(e,v,h)
    assert a['task']==e and a['seed']==s and a['split']==sp
    sl=slice(3,4) if e==81 else slice(0,2)
    assert np.isfinite(a['reconstructed']).all()
    c=a[AST+'_context']
    assert c.shape==(256,width(e,'Raw'))
    a['oracle']=np.abs(a['reconstructed'][:,sl]-c[:,sl]).mean(1)
    a['refaux']=((a['reconstructed'][:,:3].argmax(1)==c[:,:3].argmax(1)) if e==81 else
                 np.abs(a['reconstructed'][:,2:]-c[:,2:]).mean(1))
    if v in ('Raw','Std'):assert a['oracle'].max()<1.e-6
    with np.load(raw(124,s,name(e,'Full',h),sp)) as baseline:
        for src in SOURCES:
            tag=src+'_'
            for field in ('goal','index','prefix_hash','first_episode','valid_late','lengths','reward','worlds','length'):
                np.testing.assert_array_equal(a[tag+field],baseline[tag+field])
            np.testing.assert_array_equal(c,a[tag+'context'])
            ix=a[tag+'index']
            np.testing.assert_allclose(c[ix,sl],a[tag+'goal'],atol=1.e-6)
            assert np.isfinite(a[tag+'step1500']).all()
            np.testing.assert_array_equal(a[tag+'step2000'],a[tag+'stats1'])
            for phase in range(3):
                x=a.pop(tag+f'draws{phase}')
                assert x.shape==(len(ix),2,32,c.shape[1]) and np.isfinite(x).all()
                if phase==0:np.testing.assert_array_equal(x[:,0],x[:,1])
                a0=a[tag+f'stats{phase}']
                assert a0.shape==(len(ix),10) and np.isfinite(a0).all()
                if not len(ix):continue
                if v=='Raw':np.testing.assert_allclose(a0[:,:7],baseline[tag+f'stats{phase}'][:,:7],atol=2e-5)
                truth=c[ix,None,None,:].astype(float)
                x=x.astype(float)
                err=np.abs(x-truth)
                y=x[...,sl]
                mae=err[...,sl].mean((2,3))
                penalty=sum(np.abs(y-y[:,:,i:i+1]).mean((2,3)) for i in range(32))/64
                aa=((x[...,:3].argmax(-1)==truth[...,:3].argmax(-1)).mean(2) if e==81 else err[...,2:].mean((2,3)))
                rebuilt=np.c_[mae,mae[:,1]-mae[:,0],mae-penalty,y[:,0].std(1).mean(1),
                              np.abs(y[:,0].mean(1)-c[ix,sl]).mean(1),aa,err[:,0].mean((1,2))]
                np.testing.assert_allclose(rebuilt,a0,atol=4e-6)
    if h!='Gaussian':
        np.testing.assert_array_equal(a['reconstructed'],read(e,s,v,'Gaussian',sp)['reconstructed'])
    return a

def cell(e,s,v,h,sp,src=AST,phase=1,late=False):
    a=read(e,s,v,h,sp)
    x=a[src+('_stats' if phase<3 else '_step')+str(phase)]
    if late or phase==2:x=x[a[src+'_valid_late']]
    return len(x),x.mean(0) if len(x) else np.full(10,np.nan)

def mean(e,v,h,sp,src=AST,phase=1,late=False):
    cells=[cell(e,s,v,h,sp,src,phase,late) for s in SEEDS]
    rows=[r for n,r in cells if n]
    return '/'.join(str(n) for n,r in cells),np.mean(rows,0) if rows else np.full(10,np.nan)

def oracle(e,v,sp):
    return np.array([[read(e,s,v,'Gaussian',sp)[k].mean() for k in ('oracle','refaux')] for s in SEEDS])

def gate(e,v,sp):
    threshold=np.array([cell(e,s,'Raw','Gaussian',sp)[1][0] for s in SEEDS])*.25
    return bool((oracle(e,v,sp)[:,0]<=threshold).all())

def pair(e,sp,h,v1,v2,src=AST):
    w=np.random.default_rng(ES).multinomial(256,np.full(256,1/256),size=3000)
    pro=[]; boots=[]
    for s in SEEDS:
        left,right=[read(e,s,v,h,sp) for v in (v1,v2)]
        ix=left[src+'_index']
        diff=left[src+'_stats1'][:,0]-right[src+'_stats1'][:,0]
        pro.append(diff.mean() if len(ix) else np.nan)
        if len(ix):
            b=w[:,ix]
            boots.append(b@diff/np.where(b.sum(1)>0,b.sum(1),np.nan))
    return np.array(pro),np.nanquantile(np.mean(boots,axis=0),[.025,.975])

def decision(e):
    d,ci=pair(e,'OOD','Gaussian','Std','VAE')
    def metric(v,t=1):return mean(e,v,'Gaussian','OOD',phase=t)[1]
    ref,v=metric('Std'),metric('VAE')
    delta=d.mean()
    guardrail=ref[7]-v[7]<=.05 if e==81 else v[7]-ref[7]<=.02
    slow=any(abs(metric(k)[0]/metric(k,1500)[0]-1)>.20 for k in ('Std','VAE'))
    small=any(cell(e,s,'VAE','Gaussian','OOD')[0]<10 for s in SEEDS)
    if small or not gate(e,'VAE','OOD'):verdict='보류(사례 수 또는 복원)'
    elif slow:verdict='보류(학습 속도)'
    elif (d>0).all() and delta>=.1*ref[0] and v[0]<min(metric('Raw')[0],metric('AE')[0]) and guardrail:
        verdict='후보'
    elif ci[1]<.1*ref[0]:verdict='실용 개선 기각'
    else:verdict='보류'
    text=(f"**{TASK[e]} · {verdict}**. OOD Gaussian Std → VAE 목표 MAE {ref[0]:.4f} → {v[0]:.4f}. "
          f"개선 {delta:+.4f} ({delta/ref[0]:+.1%}), 세계 단위 95% 구간 [{ci[0]:+.4f}, {ci[1]:+.4f}]. "
          f"시드별 {', '.join(f'{x:+.4f}' for x in d)}. "
          f"{'통로 정확도' if e==81 else '위험 MAE'} {ref[7]:.4f} → {v[7]:.4f}.")
    return verdict,text

def audit_models():
    detail=['# 추정기의 학습 자료와 저장 시점','',
            '1,500회와 2,000회는 같은 성공 이력을 사용한 표본 MAE다. Raw 모델은 E123에서 재사용했다.','',
            '|과제|시드|표현|추정기|ID 1500|ID 2000|OOD 1500|OOD 2000|','|'+'---|'*8]
    for e,s in itertools.product(TASK,SEEDS):
        base=json.loads(file(e,s,'Raw','Gaussian').with_suffix('.input.json').read_text())
        for v,h in models(e):
            meta=json.loads(file(e,s,v,h).with_suffix('.input.json').read_text())
            assert meta['targets']==width(e,v) and meta['sha256']==base['sha256']
            if width(e,v)==width(e,'Raw'):assert meta['shared_init']==base['shared_init']
            else:
                small=json.loads(file(e,s,'PCA','Gaussian').with_suffix('.input.json').read_text())
                assert meta['shared_init']==small['shared_init']
            if v!='Raw':
                with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                    assert f['protocol']==digest(PLAN) and f['sha']==base['sha256'] and np.min(f['scale'])>=.0000999
            for i in [500,1000,1500,2000]:
                fp=file(e,s,v,h,i)
                j=json.loads(fp.with_suffix('.json').read_text())
                assert j['protocol']==digest(OLD if v=='Raw' else PLAN) and j['sha']==digest(fp) and j['rows'][-1]['train/updates']==i
            vals=[cell(e,s,v,h,sp,phase=t)[1][0] for sp,t in itertools.product(SPLITS,(1500,1))]
            detail.append(f'|{TASK[e]}|{s}|{v}|{h}|{fmt(vals)}|')
    return detail

def build():
    guard()
    results=[decision(e) for e in TASK]
    verdict=' · '.join(f'{TASK[e]} {v}' for e,(v,t) in zip(TASK,results))
    lines=['# E125 · VAE로 전체 context를 인코딩했을 때의 이력 추정','',
           *[t+'\n' for _,t in results],
           'E124와 같은 2026123124 평가 세계를 사용했다. 각 과제 ID와 OOD 각각 256개, K=20 H=75, 회차 사이 전체 공개 이력 유지. 추정기 시드는 42·43·44이며 압축기 시드는 각각 1042·1043·1044다. 성공한 과제만 진단했다. n은 세 시드별 해당 과제 수다. 결측은 0점으로 대체하지 않았다. 고정된 ASTEROIDFull 이력이 주분석이고 DPTFull은 보조다. 추정값은 행동에 사용하지 않았다.','',
           'Raw는 E124 Full, Std는 같은 좌표의 표준화, AE와 VAE는 원래 차원(4/18), PCA와 SmallVAE는 축소(2/8)다. 목표와 통로 또는 목표와 위험 8곳 모두 입력했다. VAE는 평균 MSE + 0.01 × 차원 평균 KL로 학습해 동결하고 평균 코드를 지도했다. 훈련 이력은 E124와 일치한다. 표준화와 역변환은 학습 분할에서만 추정했다. VAE와 AE는 잠재 잡음과 KL을 함께 바꾼다.','',
           '시드별 32표본 평균 후 시드에 같은 가중치를 적용했다. 표본 MAE·CRPS는 첫 성공 회차 종료 시점의 목표 좌표에서 계산했다. 가림 Δ는 성공 보상만 0으로 바꾼 MAE 증가량이다. 종료와 위치가 남고 분포 밖일 수 있다. 보조 지표는 HiddenRoute 통로 정확도(높을수록 좋음)와 DarkPoint 위험 좌표 MAE(낮을수록 좋음)다. 복원 검사는 정답을 직접 인코딩하고 복원한 전 세계의 오차다. 차이 열은 같은 성공 집단의 정답 복원 오차를 뺀 값이다. 복원 오차가 추정 오차의 수학적 하한은 아니다.','',
           '주대조의 구간은 세 학습 시드를 고정하고 동일한 세계를 3000회 짝지어 다시 뽑았다. 시드별 압축기와 추정기 효과가 섞여 있다. 과제 간 수치의 절대 크기를 비교하지 않는다. 보조 분석은 탐색적이다.','',
           '[설계](E125/registered.md) · [복원과 KL](E125/codec.md) · [시드별 결과](E125/seeds.md) · [성공 전후와 5회 추적](E125/followup.md) · [대응 차이](E125/paired.md) · [학습 속도](E125/training.md) · [설계 검토](../checks/E125-design.md)','']
    seeds=['# 학습 시드별 원본 및 성공 보상 가림','',
           '시점 0은 첫 성공 전이 직전, 1은 첫 성공 회차 종료, 2는 5회 뒤. 보조는 통로 정확도 또는 위험 MAE다.','',
           '|과제|분할|이력|표현|추정기|시드|시점|n|MAE|가림|Δ|CRPS|가림 CRPS|SD|평균값 오차|보조|가림 보조|전체 MAE|','|'+'---|'*18]
    code=['# 정답 복원과 학습 코드','',
          '정답 인코더 평균을 복원했다. 해당 분할의 전 세계에서 계산하고 같은 시드 Raw Gaussian의 성공 집단 목표 오차 25%를 한도로 썼다. 활성 차원 기준은 학습 자료에서 μ의 표준편차가 0.1 초과다. AE의 KL은 학습하지 않았다.','',
          '|과제|분할|표현|시드|차원|활성|목표 MAE|한도|보조|복원|차원별 KL|','|'+'---|'*11]
    pairs=['# 짝지은 표본 오차 차이','',
           '왼쪽−오른쪽, 양수면 오른쪽이 유리하다. 평가 세계 단위 3000회 짝 재추출. 추가 대조는 다중검정 미보정.','',
           '|과제|분할|이력|방법|왼쪽|오른쪽|42|43|44|평균|하한|상한|','|'+'---|'*12]
    follow=['# 성공 후 다섯 회차를 추적할 수 있는 동일 집단','',
            '첫 성공 직전, 첫 성공 회차 종료, 5회 뒤의 표본 MAE와 보상 가림 Δ. 추가 성공의 보상도 가렸다.','',
            '|과제|분할|이력|표현|방법|n|직전|직후|5회 뒤|직후 Δ|5회 뒤 Δ|','|'+'---|'*11]
    for e,sp,v in itertools.product(TASK,SPLITS,CASES):
        for s,(err,aux) in zip(SEEDS,oracle(e,v,sp)):
            cutoff=.25*cell(e,s,'Raw','Gaussian',sp)[1][0]
            active=kl='—'
            if v in CODECS:
                with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                    active=f['active'].sum()
                    if v!='AE':kl=', '.join(f'{x:.4f}' for x in f['kl'])
            code.append(f"|{TASK[e]}|{sp}|{v}|{s}|{width(e,v)}|{active}|{err:.4f}|{cutoff:.4f}|{aux:.4f}|{'통과' if err<=cutoff else '보류'}|{kl}|")
    for src,e,sp in itertools.product(reversed(SOURCES),TASK,SPLITS):
        lines.extend([f'## {TASK[e]} · {sp} · {src}','','|표현|추정기|n|MAE|가림 Δ|CRPS|보조|전체 MAE|정답 복원 MAE|MAE−동일 집단 복원|복원 검사|','|'+'---|'*10])
        for v,h in models(e):
            n,x=mean(e,v,h,sp,src)
            err=oracle(e,v,sp)[:,0].mean()
            matched=[]
            for s in SEEDS:
                a=read(e,s,v,h,sp)
                ix=a[src+'_index']
                if len(ix):matched.append(a['oracle'][ix].mean())
            extra=x[0]-np.mean(matched) if matched else np.nan
            ok='통과' if gate(e,v,sp) else '보류'
            lines.append(f"|{v}|{h}|{n}|{fmt([x[0],x[2],x[3],x[7],x[9],err,extra])}|{ok}|")
            prefix=f'|{TASK[e]}|{sp}|{src}|{v}|{h}|'
            for s,t in itertools.product(SEEDS,range(3)):
                count,row=cell(e,s,v,h,sp,src,t)
                seeds.append(prefix+f'{s}|{t}|{count}|{fmt(row)}|')
            late=[mean(e,v,h,sp,src,t,True) for t in range(3)]
            follow.append(prefix+late[0][0]+'|'+fmt([a[0] for n,a in late]+[a[2] for n,a in late[1:]])+'|')
        lines.append('')
        for h in HEADS:
            for a,b in [('Std','VAE'),('Raw','VAE'),('AE','VAE'),('PCA','SmallVAE'),('Raw','SmallVAE')]:
                ds,ci=pair(e,sp,h,a,b,src)
                pairs.append(f'|{TASK[e]}|{sp}|{src}|{h}|{a}|{b}|{fmt([*ds,np.nanmean(ds),*ci])}|')
    lines+=['로컬 icrl-bench에서 config.experiment_id=E125, job_type=diagnostic, phase=1을 선택하고 config.method로 그룹화한다. OOD/ASTEROIDFull/mae, mask_delta, crps, aux를 확인한다. 0은 성공 직전, 2는 5회 뒤다. 학습은 train/updates 대비 train/loss, 인코더는 train/reconstruction, train/kl이다. Raw 학습은 E123이다.']
    for tag,body in [('seeds',seeds),('followup',follow),('paired',pairs),('codec',code),('training',audit_models())]:
        (D/(tag+'.md')).write_text('\n'.join(body)+'\n')
    paths=[path(e,s,v,h,sp) for e,s,v,h,sp in itertools.product(TASK,SEEDS,CASES,HEADS,SPLITS)]
    entries=list(jobs())
    assert len(entries)==len(set(paths))==216
    report('E125',lines,verdict,paths,lambda:entries)
    text=(D/'draft.md').read_text().replace('E125, train을 선택','E125, diagnostic 또는 train을 선택')
    for m,_ in entries:
        text=text.replace(f"[{m['name']}]",f"[{m['name']} · {m['job_type']}]",1)
    (D/'draft.md').write_text(text)
if __name__=='__main__':build()
