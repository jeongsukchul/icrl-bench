"""E123. Each successful history contributes once, regardless of sample count."""
from functools import lru_cache
from itertools import product
import json
from reward_transfer import *
from shape_publish import report,package
from prefix_spec import TASKS

D=out(123)
def path(e,s,m,sp):return raw(123,s,TASK[e]+m,sp)
@lru_cache(None)
def get(e,s,m,sp):
    with np.load(path(e,s,m,sp)) as f:d=dict(f)
    assert d['seed']==s and d['task']==e and d['method']==m and d['split']==sp
    assert d['eval_seed']==ES[0] and d['protocol']==digest(PLAN)
    for src in SOURCES:
        a=extract(d,src)
        assert len(a['worlds'])==TASKS[e][1]
        idx=a['index']
        assert np.array_equal(idx,np.where((a['reward']>=1).any(1))[0])
        if m!=HEADS[0]:
            ref=extract(get(e,s,HEADS[0],sp),src)
            for key in ('index','goal','worlds','lengths','reward','first_episode','prefix_hash','valid_late'):
                np.testing.assert_equal(a[key],ref[key])
        for i in range(3):
            x=a['samples_'+str(i)]
            t=a['2000_'+str(i)]
            assert np.isfinite(t).all() and np.isfinite(x).all()
            if not i:np.testing.assert_equal(x[:,0],x[:,1])
            np.testing.assert_allclose(np.abs(x-a['goal'][:,None,None,:]).mean((2,3)),t[:,:,0],atol=1e-6)
            if len(x):
                z=x[0].astype(float)
                penalty=.5*np.abs(z[:,None]-z[:,:,None]).mean((1,2,3))
                np.testing.assert_allclose(t[0,:,0]-penalty,t[0,:,1],atol=1e-6)
    return d

def extract(d,src):return {k[len(src)+1:]:v for k,v in d.items() if k.startswith(src+'_')}
def cell(e,s,m,sp,src,phase=1,step=2000):
    a=extract(get(e,s,m,sp),src)
    x=a[f'{step}_{phase}']
    return x[a['valid_late']] if phase==2 else x

def training(e,s,m):
    name=TASK[e]+m
    dest=modeldir(123,s)
    info=json.loads((dest/(name+'.input.json')).read_text())
    final=json.loads((dest/(name+'.json')).read_text())
    assert final['sha']==digest(dest/(name+'.msgpack'))
    assert info['protocol']==final['protocol']==digest(PLAN)
    assert final['rows'][-1]['train/updates']==2000
    return info,final['rows']

def jobs():
    guard(123)
    for e,s in product(TASK,SEEDS):
        meta_data=[training(e,s,m)[0] for m in HEADS[:-1]]
        for k in ('shared_init','sha256','n_steps','archive_n'):assert len({i[k] for i in meta_data})==1
        for m in HEADS:
            task=TASK[e]
            cfg=dict(environment=task,evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),eval_seed=ES[0],
                     K=TASKS[e][2],H=2 if e==90 else TASKS[e][3],trials_per_split=TASKS[e][1],
                     retained_history=True,sources=list(SOURCES),draws=32,head=m)
            def make(typ,rows):
                meta,_=package('E123','Matched reward probes',task+'Gaussian',task+m,s,rows,**cfg)
                if typ=='train':
                    meta['id']+='fit'
                    meta['config']['updates']=2000
                meta['config'].update(comparison_suite='Usage-E123',comparison_variable='success_reward_mask',
                    training_budget='E80/81/84/90 frozen' if m=='OldGaussian' else '2000 x 64, final weights')
                meta['job_type']=typ
                meta['tags']+=['full-history','reward-transfer',task,m]
                return meta,rows
            if m!='OldGaussian':yield make('train',training(e,s,m)[1])
            rows=[]
            for phase in range(3):
                row={'phase':phase}
                for sp,src in product(SPLITS,SOURCES):
                    x=cell(e,s,m,sp,src,phase)
                    p=sp+'/'+src+'/'
                    row[p+'n']=len(x)
                    if len(x):
                        u=x.mean(0)
                        row.update({p+k:float(v) for k,v in dict(mae=u[0,0],masked=u[1,0],mask_delta=u[1,0]-u[0,0],shifted=u[2,0],crps=u[0,1],sd=u[0,2]).items()})
                rows.append(row)
            yield make('diagnostic',rows)
if __name__=='__main__' and sys.argv[1:]==['upload']:
    from e40_stream import main
    main(jobs)

def scores(u):
    return np.asarray([u[0,0],u[1,0],u[1,0]-u[0,0],u[2,0],u[0,1],u[1,1]-u[0,1],u[0,2],u[0,3]])
def cells(e,m,sp,phase=1,step=2000):
    return [cell(e,s,m,sp,src,phase,step) for s,src in product(SEEDS,SOURCES)]
def combine(xs):
    good=[a.mean(0) for a in xs if len(a)]
    return scores(np.mean(good,axis=0)) if good else np.full(8,np.nan)
def fmt(u):return '|'.join(f'{v:.5f}' if np.isfinite(v) else '—' for v in u)
def sign(x):return ', '.join(f'{v:+.4f}' if np.isfinite(v) else '—' for v in x)

def paired_interval(e,sp,other):
    # Conditional on the selected success trajectories. Reuse world indices across sources.
    # For Alchemy, a block is one order with all 48 rules.
    n=TASKS[e][1]
    group=48 if e==90 else 1
    rng=np.random.default_rng(2026122623)
    worlds=rng.multinomial(n//group,np.ones(n//group)/(n//group),size=3000)
    seeds=rng.multinomial(3,np.ones(3)/3,size=3000)
    numerator=np.zeros(3000)
    norm=np.zeros(3000)
    for j,s in enumerate(SEEDS):
        for src in SOURCES:
            a=extract(get(e,s,'FM',sp),src)
            idx=a['index']//group
            if not len(idx):continue
            x=a['2000_1']-cell(e,s,other,sp,src)
            v=x[:,1,0]-x[:,0,0]
            counts=worlds@np.bincount(idx,minlength=n//group)
            totals=worlds@np.bincount(idx,weights=v,minlength=n//group)
            numerator+=seeds[:,j]*totals/np.maximum(counts,1)
            norm+=seeds[:,j]*(counts>0)
    return np.quantile(numerator[norm>0]/norm[norm>0],[.025,.975])

def cross():
    data=[]
    for s in SEEDS:
        with np.load(D/f'cross_{s}.npz') as f:data.append(dict(f))
    result=['# 사후 교차 검사 · HiddenRoute','[원판정 유지 사유](posthoc.md). 각 출처에서 성공한 이력을 정책 시드 전체로 모은 뒤 3개 학습 시드의 각 추정기에 똑같이 제공했다. 출처별 평균에 같은 가중치를 둔다. 기존 셀의 표본 재현 오차는 절대 1e−6 이내로 검산했다. 정책 시드와 세계를 별개 독립 표본으로 간주하지 않는다.','',
     '|분할|추정기|학습|DPT 수|ASTEROID 수|MAE|가림|Δ|시간이동|CRPS|ΔCRPS|표본 SD|평균 오차|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sp,m in product(SPLITS,HEADS):
        arr=[]
        for s in SEEDS:
            items=[]
            for src in SOURCES:
                k=f'{sp}_{src}_{m}_{s}'
                x=np.concatenate([d[k] for d in data if k in d])
                assert len(x)==sum(len(cell(81,t,m,sp,src)) for t in SEEDS)
                items.append(x)
            arr.append(combine(items))
            counts=f'{len(items[0])}|{len(items[1])}'
            result.append(f'|{sp}|{m}|{s}|{counts}|{fmt(arr[-1])}|')
        result.append(f'|{sp}|{m}|평균|{counts}|{fmt(np.mean(arr,0))}|')
    (D/'cross.md').write_text('\n'.join(result)+'\n')

def build():
    entries=list(jobs())
    assert len(entries)==84
    cross()
    intro='학습 42·43·44, 평가 2026123001. 공개 완료 전이 전체 유지. 동결 DPTFull·ASTEROIDFull이 만든 동일한 이력으로 32개 추정 표본을 평가했다. 추정 표본으로 제어하지 않았다. 첫 성공 회차 종료 시점의 정답 오차이며 주행 성능을 측정하지 않는다.'
    lines=['# E123 · 성공 보상 활용의 과제별 검증','',intro,'',
           'HiddenRoute 256×20×75는 y, DarkPoint 256×20×75는 18차원 중 목표 xy, Room10 20×40×100은 목표 xy, Alchemy 1536×10×2는 48규칙의 9차원 코드다. 수는 분할별 과제×K×H다. Room10은 기존 좌표의 시작점 이동이며 Alchemy는 순서 이동이다. 정규화와 차원이 달라 절대 오차를 과제 간 합치지 않는다.','',
           '[설계](E123/registered.md) · [보완](E123/extra.md) · [시드와 이력 출처](E123/probes.md) · [학습량과 중간 평가](E123/training.md) · [대응 구간](E123/paired.md) · [사후 교차 검사](E123/cross.md) · [설계 검토](../checks/E122-123-design.md)','',
           '가림은 성공 보상만 0으로 바꾼 조건이다. Δ는 가림−원본, 양수일수록 실제 성공 보상을 보았을 때 오차가 작다. 시간 이동은 보상열을 한 칸 순환한다. CRPS는 각 좌표의 경험분포 점수이며 낮을수록 좋다. SD와 평균 오차는 표본 표준편차 및 표본 평균의 절대 오차다. OldGaussian은 기존 MLP 출력층 참조다.','']
    titles='MAE|가림|Δ|시간 이동|CRPS|ΔCRPS|SD|평균 오차|'
    sub=['# 출처·학습 시드별 고정 이력 진단',intro,'시점은 최초 성공 전이 직전, 그 회차 종료 직후, 5회차 후다. 마지막은 추적 가능한 집단에 한한다. 수는 이력 개수이고 표본 32개는 한 이력에서 반복한 것이다.','',
         '|과제|분할|추정기|시드|출처|시점|수|'+titles,'|---|---|---|---|---|---|'+'---:|'*9]
    train=['# 동일 예산과 고정 평가 이력의 학습 추이','같은 과제와 시드의 세 방법에 공통 초기 가중치와 동일 학습 이력 해시를 대조했다. 출력 차원과 손실은 다르며 마지막 모델만 판정한다. 500회마다 원본 MAE 및 CRPS를 확인했다. 이력 출처별 성공 사례 평균을 같은 비중으로 합쳤다. 사전에 고정한 평가셋을 사용하며 조기 종료나 모델 선택은 없다.','',
           '|과제|시드|추정기|파라미터|학습 전이|업데이트|손실|초|ID MAE|ID CRPS|OOD MAE|OOD CRPS|','|---|---|---|'+'---:|'*9]
    paired=['# 성공 보상 효과의 대응 차이','효과 차이 = (FM 가림−원본)−(비교군 가림−원본). 3개 훈련 시드와 세계를 교차 재표집한 사후 95% 구간(3000회). Alchemy는 48규칙을 묶어 순서 단위로 재표집했다. 성공 사례가 없는 셀은 비교 불가로 두고 구간은 남은 셀의 기술 통계다. 보조 검정 다중비교 미보정.','',
      '|과제|분할|대조|Δ 차이|구간|시드별 차이(42,43,44)|','|---|---|---|---:|---|---|']
    winners=[]
    verdicts=[]
    for e,task in TASK.items():
        for s,m in product(SEEDS,HEADS[:-1]):
            info,rows=training(e,s,m)
            for it in (500,1000,1500,2000):
                v=rows[it//100-1]
                vals=[combine([cell(e,s,m,sp,h,1,it) for h in SOURCES])[[0,4]] for sp in SPLITS]
                train.append(f"|{task}|{s}|{m}|{info['n_params']}|{info['n_steps']}|{it}|{v['train/loss']:.6g}|{v['train/seconds']:.2f}|{fmt(np.concatenate(vals))}|")
        for sp in SPLITS:
            lines+=['### '+task+' · '+sp,'','|추정기|성공 이력 수|'+titles,'|---|'+'---:|'*9]
            values={}
            for m in HEADS:
                xs=cells(e,m,sp)
                counts=[len(x) for x in xs]
                u=combine(xs)
                values[m]=u
                lines.append(f'|{m}|{sum(counts)}|{fmt(u)}|')
                for phase,label in enumerate(('직전','직후','5회 뒤')):
                    for (s,src),x in zip(product(SEEDS,SOURCES),cells(e,m,sp,phase)):
                        sub.append(f'|{task}|{sp}|{m}|{s}|{src}|{label}|{len(x)}|{fmt(combine([x]))}|')
            lines+=['']
            ok=min(counts)>=10
            for other in ('Gaussian','GMM4'):
                diff=values['FM']-values[other]
                lo,hi=paired_interval(e,sp,other)
                by=[]
                for s in SEEDS:
                    a,b=[combine([cell(e,s,m,sp,h) for h in SOURCES]) for m in ('FM',other)]
                    by.append(a[2]-b[2])
                paired.append(f'|{task}|{sp}|FM−{other}|{diff[2]:+.5f}|[{lo:+.5f},{hi:+.5f}]|{sign(by)}|')
                ok &= diff[2]>0 and diff[0]<0 and min(by)>0
            if sp=='OOD':
                if ok:winners.append(e)
                status='성공 사례 부족' if min(counts)<10 else '후보' if ok else '조건 미충족'
                verdicts.append(task+' '+status)
    verdict='여러 과제 후보' if 81 in winners and len(winners)>=3 else '여러 과제 후보 기준 미충족'
    lines[3:3]=['',f'**원판정 {verdict}** · '+', '.join(verdicts)+'.','',
                 'HiddenRoute DPT 시드 43의 성공은 두 분할 모두 0이다. 표의 HiddenRoute는 측정 가능한 5개 셀의 기술 평균으로만 읽는다. 결측은 0점으로 바꾸지 않는다. 다른 표도 같은 시드·출처 셀에 균등 가중한다.']
    lines+=['가림 및 시간 이동은 분포 밖일 수 있다. 위치·종료와 다른 단서는 남는다. 성공한 정책의 이력만 선택한 조건부 진단이다. W&B diagnostic에서 phase=1, OOD/DPTFull 및 OOD/ASTEROIDFull 아래의 mae, mask_delta, crps를 비교한다. train은 train/updates와 train/loss.']
    for name,body in [('training',train),('probes',sub),('paired',paired)]:
        (D/(name+'.md')).write_text('\n'.join(body)+'\n')
    from reward_followup import main as followup
    followup()
    lines.append('[사후 분석 · 첫 성공 전부터 5회 뒤까지 같은 이력 추적](E123/followup.md)')
    files=list((ROOT/'models/E123').glob('s*/*'))+list(D.glob('cross_*.npz'))+[D/'extra.md',D/'posthoc.md',PLAN]
    files+=[REPO/'studies/families'/name for name in ('reward_transfer.py','reward_fit.py','reward_probe.py','reward_probe_report.py','reward_cross.py','reward_followup.py','prefix_run.py','prefix_world.py','prefix_model.py')]
    write(D/'sources.json',sha256={str(p.relative_to(REPO)):digest(p) for p in files})
    report('E123',lines,verdict,[path(e,s,m,sp) for e,s,m,sp in product(TASK,SEEDS,HEADS,SPLITS)],lambda:entries)
    draft = D/'draft.md'
    text = draft.read_text().replace('E123, train을 선택', 'E123, job_type=diagnostic 또는 train을 선택')
    for meta,_ in entries:
        text = text.replace(f"[{meta['name']}]", f"[{meta['name']} · {meta['job_type']}]", 1)
    draft.write_text(text)
if __name__=='__main__' and len(sys.argv)==1:build()
