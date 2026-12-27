"""Verify frozen E233 replay, paired next-trial effects, and full adaptation curves."""
from itertools import combinations, product
import json, sys, subprocess, time, traceback
import numpy as np
from seed_handoff import (out,E,D,ROOT,REPO,ES,PLAN,M,A,SPLITS,SEEDS,G,F,jobs,tag,dest,guard,
                          reference,log,digest,cell,modeldir)
from results import curves
from commit_report import metrics
from cross_success import prefix
from shape_publish import package,report
from length_finish import publish,pending

TITLE='DarkPointCorners seed handoff'
RULE='[혼합 · 휴리스틱 포함] [휴리스틱] 평가에서 최초 목표 도달 회차가 끝나면 한 번 교체한다. 미발견이면 그대로 유지한다.'
TRAIN='[훈련 전용 정답 참조] 전체 지도를 아는 고정 Teacher. [휴리스틱] ASTEROID 초기 수집은 전문가 시연이다.'
PAIR=list(combinations(SEEDS,2))
def read(j,sp,protocol):
    s,d,m,t=j
    ref=reference(s,d,d,sp)
    with np.load(dest(*j,sp)) as f:x=dict(f)
    assert (x['seed'],x['donor'],x['method'],x['recipient_seed'],x['split'],x['eval_seed'],x['protocol'])==(*j,sp,ES,protocol)
    for k in (*G,'stamp','common'):np.testing.assert_array_equal(x[k],ref[k])
    np.testing.assert_array_equal(prefix(x['success']),x['common'])
    for k in F:
        assert x[k].shape==(256,20) and np.isfinite(x[k]).all()
        np.testing.assert_array_equal(x[k][x['common']],ref[k][x['common']])
    if s==t:
        old=reference(s,d,m,sp)
        for k in F:np.testing.assert_array_equal(x[k],old[k])
    assert ((x['length']>=1)&(x['length']<=75)).all() and (x['cost']>=0).all()
    np.testing.assert_array_equal(x['success'],x['reward'])
    return metrics(x)

def entry(j,data):
    s,d,m,t=j
    rows=[dict(episode=i+1) for i in range(20)]
    for sp,x in data.items():
        for i,row in enumerate(rows):row[sp+'/episode']=i+1
        for k,v in curves(x).items():
            for r,num in zip(rows,v):r[sp+'/'+k]=float(num)
    meta,_=package('E233',TITLE,A,tag(*j),s,rows,donor=d,recipient=m,recipient_seed=t,
                   environment='DarkPointCorners',eval_seed=ES,trials_per_split=256,K=20,H=75,
                   retained_history=True,evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),
                   source_experiment='E179',heuristic=RULE,expert=TRAIN)
    meta['job_type']='eval'
    meta['config'].update(comparison_suite=TITLE,comparison_variable='recipient model and seed',training_budget='frozen')
    meta['tags']+=['paired-eval','frozen','heuristic-switch','seed-crossover']
    return meta,rows

def vector(x):
    return np.stack([x[k] for k in ('return','cost','violation')],axis=-1)
def cumulative(x):
    v=vector(x).mean(1)
    v[:,0]*=20
    return v
def fmt(arr):
    return ' / '.join(f'{v:.3f}' for v in arr)
def interval(v):
    return f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
def paired(data,m,weights):
    rows=[]
    per=[]
    boot=[]
    for s,t in PAIR:
        ys=[];first=[]
        for u,v in ((s,t),(t,s)):
            same=data[u,m,m,u]
            cross=data[u,m,m,v]
            a=same['success']>0
            tau=np.where(a.any(1),a.argmax(1),20)
            first.append(tau)
            ys.append((vector(same)-vector(cross))[np.arange(256),np.minimum(tau+1,19)])
        mask=np.maximum(*first)<19
        aligned=mask&(first[0]==first[1])
        diff=.5*(ys[0]+ys[1])
        n=int(mask.sum())
        if n==0:raise ValueError('no shared worlds')
        den=weights@mask.astype(float)
        boot.append(np.divide(weights@(diff[:,0]*mask),den,out=np.full(len(den),np.nan),where=den>0))
        per.append(diff[mask].mean(0))
        rows.append((s,t,n,fmt(per[-1]),int(aligned.sum()),fmt(diff[aligned].mean(0)) if aligned.any() else '—'))
    mean=np.mean(per,axis=0)
    samples=np.mean(boot,axis=0)
    ci=100*np.r_[mean[0],np.nanpercentile(samples,[2.5,97.5])]
    return rows,mean,ci,np.array(per),int(np.isnan(samples).sum())

def decide(primary):
    rows,mean,ci,per,_=primary['OOD']
    valid=min(r[2] for a in primary.values() for r in a[0])>=30
    safe=all(a[1][1]/75<=.01 and a[1][2]<=1 for a in primary.values())
    verdict='보류'
    if valid and ci[0]>=5 and ci[1]>0 and np.all(per[:,0]>0) and primary['ID'][1][0]>=-.05:
        verdict='체크포인트 의존 지지 후보'
    elif valid and ci[2]<5:verdict='5%p 이상 효과 주장 중단'
    return f'ASTEROID {verdict} · OOD 다음 회차 성공률 유지−교체 {interval(ci)}%p · 양 분할 상대 안전 한도 '+('충족' if safe else '미충족')

def build(data):
    pairs=['# 대응 비교','',RULE,'','동일 수집 이력에서 같은 모델 유지−후속 모델 교체. 미발견 포함 K20 전체 차이.','',
           '|분할|수집|후속|누적 Return 차이 / 평균 Cost 차이 / 회차 위반율 차이(%p)|','|---|---|---|---|']
    detail=['# 시드 쌍별 다음 회차 차이','',RULE,'','유지−교체, 양방향 균등. 동일 시점은 첫 성공 회차까지 일치하는 사후 하위집단이다.','',
            '|분할|방법|시드 쌍|지도 수|Return / Cost / 위반율(%p)|같은 시점 수|같은 시점 Return / Cost / 위반율(%p)|','|---|---|---|---|---|---|---|']
    episodes=['# 전 회차 · '+TITLE,'',RULE,'','|분할|수집|후속|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|회차 위반 %|','|---|---|---|---|---|---|---|---|---|---|---|']
    seeds=['# 학습 시드별 결과','',RULE,'','|분할|수집|시드|후속|시드|누적 Return / 평균 Cost / 회차 위반율(%)|','|---|---|---|---|---|---|']
    primary={}
    nextrows=['|분할|방법|쌍별 지도 수|다음 성공률 차이 %p [95%]|다음 Return / Cost / 위반율 차이(%p)|빈 재표집|','|---|---|---|---|---|---|']
    summary=['|분할|수집|후속|누적 Return / 평균 Cost / 회차 위반율(%)|','|---|---|---|---|']
    rng=np.random.default_rng(233)
    for sp in SPLITS:
        w=np.array([np.bincount(a,minlength=256) for a in rng.integers(0,256,(4000,256))],float)
        x={j:data[j][sp] for j in jobs()}
        for j,v in x.items():
            s,d,m,t=j
            seeds.append(f'|{sp}|{d}|{s}|{m}|{t}|{fmt(cumulative(v).mean(0))}|')
        for d in M:
            a=paired(x,d,w)
            if d==A:primary[sp]=a
            rr,mean,ci,per,empty=a
            counts='/'.join(str(r[2]) for r in rr)
            nextrows.append(f'|{sp}|{d}|{counts}|{interval(ci)}|{fmt(mean)}|{empty}|')
            for s,t,n,v,k,b in rr:detail.append(f'|{sp}|{d}|{s}–{t}|{n}|{v}|{k}|{b}|')
            for target in (*M,'다른 시드'):
                sub=[j for j in jobs() if j[1]==d and (('다른 시드' if j[0]!=j[3] else j[2])==target)]
                assert len(sub)==(6 if target=='다른 시드' else 3)
                allx={k:np.concatenate([x[j][k] for j in sub]) for k in x[sub[0]]}
                c=curves(allx)
                summary.append(f'|{sp}|{d}|{target}|{fmt(cumulative(allx).mean(0))}|')
                if target!=d:
                    delta=np.mean([cumulative(x[s,d,d,s])-cumulative(x[s,d,m,t]) for s,_,m,t in sub],axis=(0,1))
                    pairs.append(f'|{sp}|{d}|{target}|{fmt(delta)}|')
                for i in range(20):
                    vals='|'.join(f'{c[k][i]:.4f}' for k in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation'))
                    episodes.append(f'|{sp}|{d}|{target}|{i+1}|{vals}|')
    verdict=decide(primary)
    info=['# E233 · DarkPointCorners 첫 성공 뒤 학습 시드 교체','',verdict,'',RULE,TRAIN,
          '',f'E179 동결 · 학습 42·43·44, 평가 {ES}, ID·OOD 각 256지도, K20 H75, 전 이력 유지, 매회 예산 복원. 목표 절댓값과 위험 구역 8개 좌표 공개. 추가 학습 없음.',
          '','주대조는 ASTEROID 유지−같은 방법 다른 시드. 19회 이내에 둘 다 성공한 지도를 짝짓고, 각자의 첫 성공 다음 회차에서 양방향과 세 시드 쌍을 균등 평균했다. 차이는 양수면 유지 쪽 수치가 크다. FM과 DPT는 보조다.',
          '',*nextrows,'','기존 E214 교집합 크기를 보고 주방법을 정한 개발 진단이다. 지도 4천 회 대응 재표집 구간은 훈련 시드 불확실성을 반영하지 않는다. 서로 다른 성공 시점과 경로, 학습 자료 및 선택 편향이 남는다. 이 결과만으로 기억이나 다봉성의 효과를 분리할 수 없다.',
          '', '[전 회차](E233/episodes.md) · [시드별](E233/seeds.md) · [대응 차이](E233/contrasts.md)',
          '', '모든 지도 포함 K20 결과. 다른 시드는 같은 방법의 나머지 두 시드 평균이다. 방법명으로 표시한 후속 모델은 수집자와 같은 번호의 시드를 사용했다.','',*summary]
    return verdict,info,{'episodes':episodes,'seeds':seeds,'contrasts':detail+['']+pairs}

def finish():
    protocol=guard()
    for m in M:
        ck=json.loads((D/('identity-'+m+'.json')).read_text())
        assert ck==dict(method=m,protocol=protocol,seed=42,split='ID',source=digest(cell(214,42,m,m,'ID')))
    weights=json.loads((out(214)/'weights.json').read_text())
    for s,m in product(SEEDS,M):assert digest(modeldir(179,s)/(m+'.msgpack'))==weights[f'{s}/{m}']
    paths=[dest(*j,sp) for j in jobs() for sp in SPLITS]
    assert len(paths)==len(set(paths))==90 and [p.name for p in paths]==json.loads((D/'manifest.json').read_text())['expected']
    data={j:{sp:read(j,sp,protocol) for sp in SPLITS} for j in jobs()}
    verdict,info,tables=build(data)
    for name,lines in tables.items():(D/(name+'.md')).write_text('\n'.join(lines)+'\n')
    entries=[entry(j,v) for j,v in data.items()]
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    report('E233',info,verdict,paths,lambda:entries)
    log('E233 검산 · '+verdict)
    try:
        publish([a for a in entries if pending(a)])
    except Exception:traceback.print_exc()
    try:
        text='검토 전용. 명령 실행 금지. 주대조와 교란 검토.\n'+PLAN.read_text()+'\n'+'\n'.join(info+tables['contrasts'])+'\n'+(REPO/'studies/families/seed_handoff.py').read_text()
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=text,text=True,capture_output=True,timeout=100)
        (ROOT/'checks/E233-review.err').write_text(r.stderr+('' if r.returncode==0 else r.stdout))
        if r.returncode==0:(ROOT/'checks/E233-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as exc:log('Fable 미확인 '+str(exc))
    from finalize import finalize
    finalize('E233','E233')
if __name__=='__main__' and sys.argv[1:]==['finish']:finish()

def stream():
    import fcntl
    from results import rid
    with (D/'stream.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            protocol=guard()
            if (D/'check.json').exists():return
            missing=[]
            for j in jobs():
                receipt=ROOT/'reports/wandb'/(rid('E233',tag(*j),j[0])+'.json')
                if receipt.exists():continue
                missing.append(j)
            if not missing:return
            batch=[entry(j,{sp:read(j,sp,protocol) for sp in SPLITS}) for j in missing if all(dest(*j,sp).exists() for sp in SPLITS)]
            if batch:
                try:
                    publish(batch)
                    log(f'E233 로컬 W&B · {45-len(missing)+sum(not pending(b) for b in batch)}/45개 정책·시드 조합의 전 회차 검산. Same은 E214 재사용, Plus는 새 시드 교체.')
                except Exception:
                    traceback.print_exc()
                    time.sleep(120)
            time.sleep(30)
if __name__=='__main__' and sys.argv[1:]==['stream']:stream()
