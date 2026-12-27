"""Paired E126 offline diagnostics, restricted to the registered contrasts."""
from decoder_spec import *
import numpy as np
import json
from functools import lru_cache
from decoder_jobs import jobs,LINK
import vae_report as anchor
from shape_publish import report
AST='ASTEROIDFull'
def fmt(row):
    return '|'.join(f'{x:.4f}' if np.isfinite(x) else '—' for x in row)
def path(e,s,v,h,sp):return raw(E,s,name(e,v,h),sp)

@lru_cache(maxsize=320)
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
                assert a0.shape==(len(ix),11) and np.isfinite(a0).all()
                if not len(ix):continue
                truth=c[ix,None,None,:].astype(float)
                x=x.astype(float)
                err=np.abs(x-truth)
                y=x[...,sl]
                mae=err[...,sl].mean((2,3))
                penalty=sum(np.abs(y-y[:,:,i:i+1]).mean((2,3)) for i in range(32))/64
                aa=((x[...,:3].argmax(-1)==truth[...,:3].argmax(-1)).mean(2) if e==81 else err[...,2:].mean((2,3)))
                rebuilt=np.c_[mae,mae[:,1]-mae[:,0],mae-penalty,y[:,0].std(1).mean(1),
                              np.abs(y[:,0].mean(1)-c[ix,sl]).mean(1),aa,err[:,0].mean((1,2))]
                np.testing.assert_allclose(rebuilt,a0[:,:10],atol=4e-6)
                if phase==1:
                    action=a.pop(tag+'actions')
                    assert action.shape==(len(ix),32,16,2)
                    np.testing.assert_allclose(np.abs(action-a['teacher'][ix,None]).mean((1,2,3)),a0[:,10],atol=1e-6)
    if (v,h)!=('Coord','Gaussian'):
        ref=read(e,s,'Coord','Gaussian',sp)
        for k in ('query','teacher'):
            np.testing.assert_array_equal(a[k],ref[k])
    a['true_mae']=np.abs(a['true_action']-a['teacher']).mean((1,2))
    assert np.isfinite(a['true_mae']).all()
    if h!='Gaussian':
        np.testing.assert_array_equal(a['reconstructed'],read(e,s,v,'Gaussian',sp)['reconstructed'])
    return a

def cell(e,s,v,h,sp,src=AST,phase=1,late=False):
    a=read(e,s,v,h,sp)
    x=a[src+('_stats' if phase<3 else '_step')+str(phase)]
    if late or phase==2:x=x[a[src+'_valid_late']]
    return len(x),x.mean(0) if len(x) else np.full(11,np.nan)

def mean(e,v,h,sp,src=AST,phase=1,late=False):
    cells=[cell(e,s,v,h,sp,src,phase,late) for s in SEEDS]
    rows=[r for n,r in cells if n]
    return '/'.join(str(n) for n,r in cells),np.mean(rows,0) if rows else np.full(11,np.nan)

def oracle(e,v,sp):
    return np.array([[read(e,s,v,'Gaussian',sp)[k].mean() for k in ('oracle','refaux')] for s in SEEDS])

def gate(e,v,sp):
    threshold=np.array([anchor.cell(e,s,'Raw','Gaussian',sp)[1][0] for s in SEEDS])*.25
    return bool((oracle(e,v,sp)[:,0]<=threshold).all() and min(active(e,s,v) for s in SEEDS)>0)

@lru_cache(None)
def active(e,s,v):
    with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:return int(f['active'].sum())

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
    d,ci=pair(e,'OOD','Gaussian','Act','Delta')
    def metric(v,t=1):return mean(e,v,'Gaussian','OOD',phase=t)[1]
    ref,v=metric('Act'),metric('Delta')
    delta=d.mean()
    guardrail=ref[7]-v[7]<=.05 if e==81 else v[7]-ref[7]<=.02
    slow=any(abs(metric(k)[0]/metric(k,1500)[0]-1)>.20 for k in ('Act','Delta'))
    small=any(cell(e,s,'Delta','Gaussian','OOD')[0]<10 for s in SEEDS)
    bad=[k for k in ('Act','Delta') if not gate(e,k,'OOD')]
    if small:verdict='보류(사례 수)'
    elif bad:verdict='보류(좌표 판독 또는 비활성 '+','.join(bad)+')'
    elif slow:verdict='보류(학습 속도)'
    elif (d>0).all() and delta>=.1*ref[0] and v[10]<=ref[10]+.01 and guardrail:
        verdict='후보'
    elif ci[1]<.1*ref[0]:verdict='실용 개선 기각'
    else:verdict='보류'
    text=(f"**{TASK[e]} · {verdict}**. OOD Gaussian Act → Delta 목표 MAE {ref[0]:.4f} → {v[0]:.4f}. "
          f"개선 {delta:+.4f} ({delta/ref[0]:+.1%}), 세계 단위 95% 구간 [{ci[0]:+.4f}, {ci[1]:+.4f}]. "
          f"행동 MAE {ref[10]:.4f} → {v[10]:.4f}. 시드별 {', '.join(f'{x:+.4f}' for x in d)}. "
          f"{'통로 정확도' if e==81 else '위험 MAE'} {ref[7]:.4f} → {v[7]:.4f}.")
    return verdict,text

def audit_models():
    detail=['# 추정기의 학습 자료와 저장 시점','',
            '1,500회와 2,000회는 같은 성공 이력을 사용한 표본 MAE다. Coord 모델은 E125에서 재사용했다.','',
            '|과제|시드|표현|추정기|ID 1500|ID 2000|OOD 1500|OOD 2000|','|'+'---|'*8]
    for e,s in itertools.product(TASK,SEEDS):
        base=json.loads(file(e,s,'Raw','Gaussian').with_suffix('.input.json').read_text())
        for v,h in models(e):
            meta=json.loads(file(e,s,v,h).with_suffix('.input.json').read_text())
            assert meta['targets']==width(e,v) and meta['sha256']==base['sha256']
            assert meta['shared_init']==base['shared_init']
            if v!='Coord':
                with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                    assert f['protocol']==digest(PLAN) and f['sha']==base['sha256'] and np.min(f['scale'])>=.0000999
            for i in [500,1000,1500,2000]:
                fp=file(e,s,v,h,i)
                j=json.loads(fp.with_suffix('.json').read_text())
                assert j['protocol']==digest(previous.PLAN if v=='Coord' else PLAN) and j['sha']==digest(fp) and j['rows'][-1]['train/updates']==i
            vals=[cell(e,s,v,h,sp,phase=t)[1][0] for sp,t in itertools.product(SPLITS,(1500,1))]
            detail.append(f'|{TASK[e]}|{s}|{v}|{h}|{fmt(vals)}|')
    return detail

def verify_cpu():
    lines=['# CPU 판독 대조와 보조 진단','','정답 코드로 읽은 Teacher 행동을 같은 질의에서 두 세계씩 연속으로 짝지었다. Δ MAE는 짝별 행동 차이 오차다. 사후 기술통계다. 실제 행동에 사용하지 않았다.','','|과제|분할|표현|시드|목표 MAE|행동 MAE|Δ MAE|','|'+'---|'*7]
    rows=set()
    for row in (ROOT/'checks/E126-cpu.log').read_text().splitlines():
        if not row.startswith(('80 ','81 ')):continue
        e,s,sp,v,rec,limit,act,rel=row.split()
        e,s=int(e),int(s)
        assert (e,s,sp,v) not in rows
        rows.add((e,s,sp,v))
        for h in HEADS:
            a=read(e,s,v,h,sp)
            np.testing.assert_allclose([a['oracle'].mean(),a['true_mae'].mean()],[float(rec),float(act)],atol=1e-5)
            np.testing.assert_allclose(float(limit),anchor.cell(e,s,'Raw','Gaussian',sp)[1][0]*.25,atol=1e-5)
        lines.append(f'|{TASK[e]}|{sp}|{v}|{s}|'+fmt(list(map(float,[rec,act,rel])))+'|')
    assert rows==set(itertools.product(TASK,SEEDS,SPLITS,CASES))
    (D/'cpu.md').write_text('\n'.join(lines)+'\n')

def build():
    guard()
    results=[decision(e) for e in TASK]
    verdict=' · '.join(f'{TASK[e]} {v}' for e,(v,t) in zip(TASK,results))
    lines=['# E126 · VAE의 복원 대상을 바꾸면 이력에서 무엇을 추정하는가','',
           *[t+'\n' for _,t in results],
           '평가 2026123124, 과제별 ID/OOD 각 256세계, K20 H75, 회차 간 이력 유지. 학습 42·43·44, 인코더 1042·1043·1044. 동결 ASTEROIDFull 주분석, DPTFull 보조. 첫 성공 회차 종료의 이력 추정 진단이다. 행동은 교체하지 않았다. 성공 세계만 진단하며 HiddenRoute DPTFull 시드 43은 성공이 없다. 구간은 학습 시드를 고정하고 평가 세계만 3000회 대응 재추출했다.','',
           'Coord는 E125의 좌표 VAE를 공통 구조로 다시 판독했다. Var는 다음 위치와 성공, Event는 여기에 비용 발생을 더한다. Act는 같은 관측에서 두 절대 행동, Delta는 그 차이를 복원한다. Joint는 Event와 Delta, JointC는 여기에 좌표 복원을 더한다. 모든 표현에 별개로 학습한 동일 구조의 측정용 MLP로 표본 32개를 하나씩 판독한다. 보조는 HiddenRoute 통로 정확도 또는 DarkPoint 위험 위치 MAE다. 가림 Δ는 성공 보상만 제거했을 때의 오차 증가량이다. 행동은 훈련 관측 16개에서 Teacher와의 MAE이며 반사실 질의가 도달 가능한 상태라는 보장은 없다.','',
           '[설계](E126/registered.md) · [정답 코드 판독 및 KL](E126/codec.md) · [시드별](E126/seeds.md) · [5회 추적](E126/followup.md) · [대응 차이](E126/paired.md) · [학습 속도](E126/training.md) · [기준선](E126/anchors.md) · [행동 차이 및 CPU 검산](E126/cpu.md) · [설계 검토](../checks/E126-design.md)','']
    verify_cpu()
    anchors=['# E125 고정 기준선','','E125 원래 판독 방식을 썼다. Coord와 E125 VAE는 같은 encoder와 이력 모델이며 판독기만 다르다. 각 수치는 목표 MAE다.','','|과제|분할|이력|추정기|Raw|Std|AE|VAE|Coord|','|'+'---|'*9]
    for e,sp,src,h in itertools.product(TASK,SPLITS,SOURCES,HEADS):
        rows=[anchor.mean(e,v,h,sp,src)[1][0] for v in ('Raw','Std','AE','VAE')]
        anchors.append(f'|{TASK[e]}|{sp}|{src}|{h}|'+fmt(rows+[mean(e,'Coord',h,sp,src)[1][0]])+'|')
    (D/'anchors.md').write_text('\n'.join(anchors)+'\n')
    seeds=['# 학습 시드별 원본 및 성공 보상 가림','',
           '시점 0은 첫 성공 전이 직전, 1은 첫 성공 회차 종료, 2는 5회 뒤. 보조는 통로 정확도 또는 위험 MAE다.','',
           '|과제|분할|이력|표현|추정기|시드|시점|n|MAE|가림|Δ|CRPS|가림 CRPS|SD|평균값 오차|보조|가림 보조|전체 MAE|행동 MAE|','|'+'---|'*19]
    code=['# 정답 복원과 학습 코드','',
          '정답 인코더 평균을 복원했다. 해당 분할의 전 세계에서 계산하고 같은 시드 Raw Gaussian의 성공 집단 목표 오차 25%를 한도로 썼다. 활성 차원 기준은 학습 자료에서 μ의 표준편차가 0.1 초과다.','',
          '|과제|분할|표현|시드|차원|활성|목표 MAE|한도|보조|복원|행동 MAE|차원별 KL|','|'+'---|'*12]
    pairs=['# 짝지은 표본 오차 차이','',
           '왼쪽−오른쪽, 양수면 오른쪽이 유리하다. 평가 세계 단위 3000회 짝 재추출. 추가 대조는 다중검정 미보정.','',
           '|과제|분할|이력|방법|왼쪽|오른쪽|42|43|44|평균|하한|상한|','|'+'---|'*12]
    follow=['# 성공 후 다섯 회차를 추적할 수 있는 동일 집단','',
            '첫 성공 직전, 첫 성공 회차 종료, 5회 뒤의 표본 MAE와 보상 가림 Δ. 추가 성공의 보상도 가렸다.','',
            '|과제|분할|이력|표현|방법|n|직전|직후|5회 뒤|직후 Δ|5회 뒤 Δ|','|'+'---|'*11]
    for e,sp,v in itertools.product(TASK,SPLITS,CASES):
        for s,(err,aux) in zip(SEEDS,oracle(e,v,sp)):
            cutoff=.25*anchor.cell(e,s,'Raw','Gaussian',sp)[1][0]
            with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                n_active=f['active'].sum()
                kl=', '.join(f'{x:.4f}' for x in f['kl'])
            code.append(f"|{TASK[e]}|{sp}|{v}|{s}|{width(e,v)}|{n_active}|{err:.4f}|{cutoff:.4f}|{aux:.4f}|{'통과' if err<=cutoff and n_active else '보류'}|{read(e,s,v,'Gaussian',sp)['true_mae'].mean():.4f}|{kl}|")
    for src,e,sp in itertools.product(reversed(SOURCES),TASK,SPLITS):
        lines.extend([f'## {TASK[e]} · {sp} · {src}','','|표현|추정기|n|MAE|가림 Δ|CRPS|보조|행동 MAE|정답 복원 MAE|MAE−동일 집단 복원|복원 검사|','|'+'---|'*10])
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
            lines.append(f"|{v}|{h}|{n}|{fmt([x[0],x[2],x[3],x[7],x[10],err,extra])}|{ok}|")
            prefix=f'|{TASK[e]}|{sp}|{src}|{v}|{h}|'
            for s,t in itertools.product(SEEDS,range(3)):
                count,row=cell(e,s,v,h,sp,src,t)
                seeds.append(prefix+f'{s}|{t}|{count}|{fmt(row)}|')
            late=[mean(e,v,h,sp,src,t,True) for t in range(3)]
            follow.append(prefix+late[0][0]+'|'+fmt([a[0] for n,a in late]+[a[2] for n,a in late[1:]])+'|')
        lines.append('')
        for h in HEADS:
            for a,b in [('Act','Delta'),('Var','Event'),('Delta','Joint'),('Joint','JointC')]+[('Coord',v) for v in CODECS]:
                ds,ci=pair(e,sp,h,a,b,src)
                pairs.append(f'|{TASK[e]}|{sp}|{src}|{h}|{a}|{b}|{fmt([*ds,np.nanmean(ds),*ci])}|')
    lines+=['로컬 icrl-bench에서 config.experiment_id=E126, job_type=diagnostic, phase=1을 선택하고 config.method로 그룹화한다. OOD/ASTEROIDFull/mae, mask_delta, crps, aux를 확인한다. 0은 성공 직전, 2는 5회 뒤다. 학습은 train/updates 대비 train/loss, 인코더는 train/reconstruction, train/kl이다. 행동은 action_mae. Coord 원 학습은 E125다.']
    for tag,body in [('seeds',seeds),('followup',follow),('paired',pairs),('codec',code),('training',audit_models())]:
        (D/(tag+'.md')).write_text('\n'.join(body)+'\n')
    paths=[path(e,s,v,h,sp) for e,s,v,h,sp in itertools.product(TASK,SEEDS,CASES,HEADS,SPLITS)]
    from decoder_summary import summary
    summary()
    entries=list(jobs())
    assert len(entries)==312 and len(set(paths))==252
    report('E126',lines,verdict,paths,lambda:entries)
    text=(D/'draft.md').read_text().replace('E126, train을 선택','E126, diagnostic 또는 train을 선택')
    for m,_ in entries:
        text=text.replace(f"[{m['name']}]",f"[{m['name']} · {m['job_type']}]",1)
    (D/'draft.md').write_text(text)
if __name__=='__main__':build()
