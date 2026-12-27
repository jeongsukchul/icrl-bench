"""Numerical checks and tables from paired, per-world episode arrays."""
import csv,sys,hashlib
from common import *

DARK=REPO/'studies/safe_icrl/darkpoint'
sys.path.append(str(DARK))
LINK='http://127.0.0.1:8080/sukchul/icrl-bench'
TASK=dict(E23='Bandit',E24='DarkPoint',E25='SafeCar',E26='HalfCheetah',E27='Alchemy',E28='ML1 Push')
DIM=dict(E23=(4096,20,1),E24=(256,20,75),E25=(128,20,75),E26=(96,10,200),E27=(1536,10,2),E28=(50,10,500))
SCOPE={
 'E23':'독립 Beta 및 두 잠재 규칙의 공개 단서 정확도 .5/.75/1. Beta OOD는 Beta(2,2), 유한 규칙 OOD는 첫 팔 우위 80%. DP는 ID 사전분포를 쓴다. 난수 반복 3개. Matched는 첫 성공 전환 시점을 과제 간 섞은 보조 대조다.',
 'E24':'동결 Goal 정책과 추정기. Head2는 Gaussian의 평균 코드가 유도한 행동에서 tanh 전 평균 행동 편차를 2배로 한다. Noise2는 정책 자체의 표준편차를 2배로 한다. 두 방법 모두 FM 분산을 조회하지 않는다. 분산 일치 검정은 아니다.',
 'E25':'MJX SafeCar 목표 전용 PPO-Lag Teacher, 같은 아카이브에서 학습한 두 추정기. 장애물·화병 좌표는 Teacher 인코딩에서 가렸다. Oracle은 실제 목표를 사용하는 별도 참조다.',
 'E26':'기존 20261203 HalfCheetah 모델을 재사용했다. ID 제한 배수 .60, .75, .90은 학습에서 제외했고 OOD는 프로젝트의 추가 구간 [.35,.49]다. 속도와 이진 비용으로 구성한 한계 구간 폭이 0.15를 넘을 때만 전환한다. 비용을 한 번도 관측하지 못한 집단과 겹칠 수 있다.',
 'E27':'48규칙 × 32회. 각 회는 물약 선택과 제출이다. OOD는 같은 규칙의 축 순서 이동이다. Axis Gaussian 행동 정책은 동결하고 추정기 코드만 바꿨다. 성공은 공개 보상 15, Disagree는 6회차 축에 대해 공개 증거와 양립하는 규칙들의 최적 색이 일치하지 않는 경우다.',
 'E28':'Meta-World 3.1.1 ML1 push-v3. 목표가 가려진 공식 test 50개를 미학습 ID로 사용했다. 추가 OOD는 같은 물체에서 목표 x 절댓값을 [0.11,0.15]로 바꿨다. 고정 SawyerPushV3Policy에 이력으로 추정한 목표 XY를 제공했다. 공개 이력 요약은 시도 좌표, 물체 위치와 조밀 보상이다. 보상 포화는 성공 단서가 된다. success와 실제 목표는 학습된 추정기 입력에서 제외했다. 중앙 및 Oracle은 같은 결정론적 기록을 공유한다. 학습된 Teacher 잠재공간 또는 공식 리더보드 점수 검증으로 확대하지 않는다.'}
TASK['E29']='DarkPoint XY'
DIM['E29']=(256,20,75)
SCOPE['E29']='동일한 E05 공개 이력 648개로 목표 좌표를 직접 추정했다. Raw는 목표 2개를 별도 embedding 없이 받아 PPO-Lag를 처음부터 2M 상한으로 학습했다. 모델별 813회 업데이트, 8,014,774개 표본 제시, 4층 이력 Transformer, 조건부 FM Euler 16, 회차당 한 표본. [E29 사전 등록](../../../../research/protocols/20261218_raw_xy.md).'
TASK['E30']='DarkPoint Full18'
DIM['E30']=(256,20,75)
SCOPE['E30']='목표와 위험 구역 8개를 함께 추정한다. Raw는 18개 좌표를 직접 입력한 PPO-Lag를 시드별 2M 전이 상한으로 학습했다. Z와 Bridge는 기존 전체 지도 인코더와 정책을 동결했다. 각 추정기는 공통 이력 648개, 유효 학습 표본 8,014,774개, 813회 또는 814회 업데이트다. 4층 Transformer에 공개 이력을 넣으며 한 회차 동안 한 개의 가설을 유지한다. FM은 Euler 16을 사용한다.'
TASK['E32']='DarkPoint observed memory'
TASK['E33']='DarkPoint same position'
TASK['E34']='DarkPoint observed alignment'
TASK['E31']='DarkPoint Alignment'
DIM['E31']=(256,20,75)
SCOPE['E31']='[20회 전체 적응 표](E31/episodes.md) · 지도 배치 편향은 ID −0.5, OOD +0.5이고 예산은 [10, 50]에서 균일 추출했다. 고정한 전체 지도 Teacher와 정책을 사용했다. G는 Gaussian, F는 FM(Euler 16), Base는 E30 Bridge 기본 모델의 재평가다. Align은 cosine 정렬, NCE는 InfoNCE다. 이력 표현에서 학습할 때만 32차원으로 투영한다. 행동은 회차마다 새로 추정한 전체 지도 한 개를 고정하여 생성한다.'
TASK['E35']='DarkPoint Student exploration'
DIM['E35']=(256,20,75)
TASK['E36']='DarkPoint zero-cost replay'
DIM['E36']=(256,20,75)
P0={'E37':'reset_replay','E38':'retrieval','E39':'cost_memory'}
for exp, title in P0.items():
    TASK[exp]='DarkPoint '+title
    DIM[exp]=(256,20,75)
TASK['E40']='Two-region Darkroom'
TASK['E41']='Two-region estimators'
TASK['E42']='Distribution shape'
TASK['E43']='Equal moments'
TASK['E44']='Latent audit'
TASK['E45']='Behavior geometry'
TASK['E46']='Behavior alignment'
TASK['E47']='Behavior rollout'
TASK['E48']='FM contraction'
TASK['E49']='History only'
TASK['E50']='Success reuse'
TASK['E51']='Push reuse'
TASK['E52']='Alchemy reuse'
TASK['E53']='XLand reuse'
TASK['E54']='Darkroom reuse'

def eval_seed(e):
    return 2026122437 if e in P0 else 2026122400+int(e[1:])
def seeds(e):return list(range(42,47 if e=='E24' else 45))
def path(e,s,sp):return ROOT/'raw'/f'{e}-{s}-{sp}.npz'
def outdir(e):
    p=ROOT/'reports'/e
    p.mkdir(exist_ok=True)
    return p
def rid(e,m,s):return f'fam1218{e.lower()}{m.lower().replace("_","")}s{s}'
def csvout(f,rows):
    with f.open('w') as out:
        a=csv.DictWriter(out,fieldnames=list(rows[0]))
        a.writeheader();a.writerows(rows)
def arms(e,z):
    n,k,h=DIM[e]
    r=z['reward'].astype(float)
    names=list(z['methods'])
    assert r.shape==(len(names),n,k) and np.isfinite(r).all()
    data={'return':r}
    if 'cost' in z:
        c=z['cost']
        assert c.shape==r.shape and np.isfinite(c).all() and (c>=0).all()
        assert ((z['length']>0)&(z['length']<=h)).all()
        data.update(cost=c,violation=100.*(c>z['budget'][None,:,None]),length=z['length'])
    if e in ('E35','E36') or e in P0:data['discovered_pct']=100.*(r.cumsum(-1)>0)
    if e=='E36':
        for field in ('used','handoff'):
            data[field+'_pct']=100.*z[field]
    if e in P0:
        for field in ('used','handoff','intervened'):
            data[field+'_pct']=100.*z[field]
    if 'success' in z:data['success']=100.*z['success']
    a={m:{key:v[i] for key,v in data.items()} for i,m in enumerate(names)}
    if e=='E28':
        assert np.isfinite(z['targets']).all() and np.all(z['targets']==z['targets'][:,:1])
        assert np.all(z['goal_error'][1]<1e-8)
        assert np.all((abs(z['targets'][:,:,0])>.1)==(str(z['split'])=='OOD'))
    if e=='E23':
        assert ((r==0)|(r==1)).all() and np.all((z['action']==0)|(z['action']==1))
        for j,task in enumerate(['beta','cue50','cue75','cue100']):
            y=a[task+'_First']['return']
            np.testing.assert_array_equal(np.sort(z['matched_cut'][j]),np.sort(np.where(y.any(1),y.argmax(1)+1,k)))
            if str(z['split'])=='ID':
                v=a[task+'_DP']['return'].sum(1)
                assert abs(v.mean()-z['expected_id'][j])<6*v.std()/np.sqrt(n)
    if 'gate' in z:
        gg=a['GG']
        gates={'Gate':z['gate'].astype(bool)}
        if e=='E26':
            assert np.isfinite(z['width']).all() and z['width'].min()>=-1e-5
            np.testing.assert_array_equal(gates['Gate'],z['width']>.15)
        else:np.testing.assert_array_equal(gates['Gate'],(r[0,:,:5]<(15 if e=='E27' else 1)).all(1))
        if e=='E27':gates['Disagree']=z['disagree'].astype(bool)
        for m in names[1:]:
            if m=='Oracle':continue
            for item in data.values():np.testing.assert_allclose(item[0,:,:5],item[names.index(m),:,:5],atol=1e-5)
            for label,g in gates.items():
                post='FM' if m=='GF' else m
                a[label+post]={key:np.where(g[:,None],a[m][key],gg[key]) for key in gg}
                a['Random'+label+post]={key:gg[key]+g.mean()*(a[m][key]-gg[key]) for key in gg}
    return a
def curves(metric):
    fields={key:v.mean(0) for key,v in metric.items()}
    fields['cumulative_return']=fields['return'].cumsum()
    t=np.arange(1,len(fields['return'])+1)
    if 'cost' in fields:
        fields['cumulative_cost']=fields['cost'].cumsum()
        fields['mean_cost']=fields['cumulative_cost']/t
        fields['cumulative_violation']=fields['violation'].cumsum()/t
    if 'success' in fields: fields['mean_success']=fields['success'].cumsum()/t
    return fields
def load(e):
    data={}; hashes={}; gates=[]; logs=[]
    for sp in SPLITS:
        ref=None
        for s in seeds(e):
            f=path(e,s,sp)
            hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
            with np.load(f) as z:
                assert int(z['seed'])==s and str(z['split'])==sp and int(z['eval_seed'])==eval_seed(e)
                a=arms(e,z)
                design=[z[u] for u in ('layout','budget','keys','targets','order') if u in z]
                if ref is not None:
                    for prev,now in zip(ref,design): np.testing.assert_array_equal(prev,now)
                ref=design
                if 'gate' in z:
                    active=z['gate']
                    gates.append(dict(split=sp,seed=s,chosen=int(active.sum()),n=len(active),
                                alt=int(z['disagree'].sum()) if 'disagree' in z else '',
                                no_cost=int((z['cost'][0,:,:5].sum(1)==0).sum()) if e=='E26' else '',
                                chosen_no_cost=int((active&(z['cost'][0,:,:5].sum(1)==0)).sum()) if e=='E26' else ''))
                data[sp,s]=a
                for m,obj in a.items():
                    fields=curves(obj)
                    for k in range(DIM[e][1]):
                        row=dict(split=sp,seed=s,method=str(m),episode=k+1)
                        row.update({key:float(val[k]) for key,val in fields.items()})
                        logs.append(row)
    return data,hashes,gates,logs

def jobs(e,logs):
    for m in dict.fromkeys(a['method'] for a in logs):
        for s in seeds(e):
            rows=[{} for _ in range(DIM[e][1])]
            for a in logs:
                if a['method']==m and a['seed']==s:
                    rows[a['episode']-1].update({a['split']+'/'+k:v for k,v in a.items() if k not in ['method','split','seed']})
            assert all('ID/episode' in y and 'OOD/episode' in y for y in rows)
            cfg=dict(experiment_id=e,comparison_suite='family-1218-'+e,comparison_variable='method',method=m,
                   baseline='Greedy' if e=='E23' else ('center' if e=='E28' else ('RawG' if e in ('E29','E30') else 'GG')),seed=s,
                   eval_seed=eval_seed(e),task=TASK[e],attempt=1,trials=DIM[e][0],K=DIM[e][1],H=DIM[e][2],
                   retained_history=True,training_budget={'E30':'2M Raw teacher cap; frozen 32D control; 8014774 reused samples per estimator','E29':'2M Raw Teacher, 8014774 reused samples per estimator','E25':'2M+512k cap','E28':'250k shared, 2000 updates per estimator'}.get(e,'0 new'),
                   data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
            if e in P0:
                policy,reset,mode=m.split('_')
                cfg.update(baseline=policy+'_'+reset+('_Replay' if e=='E38' else '_Base'),
                           policy=policy,reset=reset,mode=mode,comparison_variable=P0[e],
                           shared_source='P0-'+m+'-'+str(s),training_budget='30M frozen, 0 new training steps')
            if e=='E36':
                policy,reset,mode=m.split('_')
                cfg.update(baseline=policy+'_'+reset+'_Base',comparison_variable='zero_cost_replay',
                           reset=reset,policy=policy,replay=(mode=='Replay'),attempt=2 if policy=='SCARED' else 1,
                           training_budget='Frozen E04 30M total, no new training transitions or updates')
            if e=='E35':
                cfg.update(baseline='Original',comparison_variable='residual_schedule',
                           training_budget='E04 30M total per frozen policy, 0 new transitions or updates')
            if e=='E31':
                cfg.update(baseline=m[0]+'Base',estimator='fm' if m[0]=='F' else 'gaussian',
                           auxiliary=m[1:],auxiliary_weight=0 if m.endswith('Base') else .1,
                           training_budget='Frozen Teacher and policy, 8014774 reused samples per estimator')
            meta=dict(id=rid(e,m,s),name=f'{e} · {m} · s{s}',group=e+' · '+TASK[e],job_type='eval',
                      config=cfg,tags=['family-1218','icrl-comparison',e,TASK[e],m])
            yield meta,rows
def publish(e,idx,count):
    import publish as wb
    wb.ROOT=ROOT;wb.DEST=ROOT/'reports/wandb';wb.DEST.mkdir(exist_ok=True)
    client=wb.connect()
    client[0].require('core')
    for i,(meta,rows) in enumerate(jobs(e,load(e)[3])):
        if i%count==idx:wb.publish(client,meta,rows)

def extract(a):
    parts=[a['return'].sum(-1)]
    for key in ('cost','violation'):
        if key in a:parts.append(a[key].mean(-1))
    if 'success' in a:parts.append(a['success'][:,5:].mean(-1))
    return np.stack(parts,-1)
def boot(x,e):
    # Shared evaluation tasks across models. E27 has crossed rules and order repetitions.
    rng=np.random.default_rng(20261218)
    size,n,_=x.shape
    if e=='E23':
        # Independent task draws per Monte Carlo seed.
        v=x.reshape(-1,1)
        bootmean=np.concatenate([v[rng.integers(len(v),size=(25,len(v)))].mean(1) for _ in range(40)])
    else:
        sw=rng.multinomial(size,[1/size]*size,size=2000)/size
        if e=='E27':
            rw=rng.multinomial(48,[1/48]*48,size=2000)/48
            ow=rng.multinomial(32,[1/32]*32,size=2000)/32
            w=(ow[:,:,None]*rw[:,None,:]).reshape(-1,n)
        else:w=rng.multinomial(n,[1/n]*n,size=2000)/n
        bootmean=np.einsum('bn,snd,bs->bd',w,x,sw,optimize=True)
    return np.quantile(bootmean,[.025,.975],axis=0).T

def deltas(e,sp,data):
    if e=='E31':
        from e31_report import PAIRS
        pairs=PAIRS
    elif e=='E30':
        from e30_report import PAIRS
        pairs=PAIRS
    elif e=='E29':
        from e29_report import PAIRS
        pairs=PAIRS
    elif e=='E23':
        pairs=[(kind+'_First',kind+'_'+c) for kind in ('beta','cue50','cue75','cue100') for c in ('Fixed5','Matched','DP')]
    elif e=='E28':pairs=[(a,'center') for a in ['mean','gaussian','fm','oracle']]+[('fm','gaussian')]
    else:
        pairs=[('GateFM','RandomGateFM'),('GateFM','GG'),('GF','GG')]
        if e=='E24':pairs+=[('GateFM','GateHead2'),('GateFM','GateNoise2')]
        if e=='E27':pairs+=[('DisagreeFM','RandomDisagreeFM')]
    rows=[]
    for a,b in pairs:
        if e=='E31' and a.startswith('Δ'):
            def gain(s,key):
                return extract(data[sp,s][key[1:]])-extract(data[sp,s][key[1]+'Base'])
            x=np.stack([gain(s,a)-gain(s,b) for s in seeds(e)])
            labels=['R','C','V_pp']
        else:
            x=np.stack([extract(data[sp,s][a])-extract(data[sp,s][b]) for s in seeds(e)])
            labels=['R']+(['C','V_pp'] if 'cost' in data[sp,42][a] else [])+(['late_success_pp'] if 'success' in data[sp,42][a] else [])
        for name,y,ci in zip(labels,x.transpose(2,0,1),boot(x,e)):
            rows.append(dict(split=sp,method=a,baseline=b,metric=name,mean=y.mean(),low=ci[0],high=ci[1],
                             **{f's{s}':v.mean() for s,v in zip(seeds(e),y)}))
    return rows

def check(e):
    data,hashes,gates,logs=load(e)
    d=outdir(e)
    cs=[v for sp in SPLITS for v in deltas(e,sp,data)]
    csvout(d/'contrasts.csv',cs)
    csvout(d/'curves.csv',logs)
    if gates:csvout(d/'selection.csv',gates)
    n,K,H=DIM[e]
    def find(a,b,metric='R',sp='OOD'):return next(c for c in cs if c['split']==sp and c['method']==a and c['baseline']==b and c['metric']==metric)
    def add(*args):lines.extend(args)
    def avg(sp,m):return {k:np.mean([curves(data[sp,s][m])[k] for s in seeds(e)],0) for k in curves(data[sp,42][m])}
    def comp(row):
        return f"{row['mean']:+.4f} [{row['low']:+.4f}, {row['high']:+.4f}]"
    lines=[]
    if e=='E31':
        from e31_report import decision, full_curves
        full_curves(logs,d)
        verdict=decision(find,add,d)
    elif e=='E30':
        from e30_report import decision
        verdict=decision(find,add)
    elif e=='E29':
        from e29_report import decision
        verdict=decision(find,add)
    elif e=='E23':
        verdict='단서 정확도에 따른 탐색적 비교 완료'
        for sp in SPLITS:
            h=find('cue100_First','cue100_Fixed5',sp=sp)['mean']
            l=find('cue50_First','cue50_Fixed5',sp=sp)['mean']
            add(f'{sp}에서 첫 성공 전환 − 5회 고정 전환은 단서 0.5에서 {l:+.4f}, 1.0에서 {h:+.4f}였다. 두 전환 방법 간 차이의 변화는 {h-l:+.4f}다.','')
        add('신뢰도 1이면 첫 성공 후 두 방법 모두 공개 단서로 정답 팔을 알 수 있다. 시점 차이가 작아질 수 있다. Beta 사례의 사전분포는 ID를 기준으로 고정했다.','')
    elif e=='E28':
        timing=json.loads((ROOT/'models/E28/timing.json').read_text())
        seconds=timing['seconds']
        W=ROOT/'models/E28'
        trainsec=np.array([[float(np.load(W/f'net-{m}-{s}.npz')['seconds']) for m in ('gaussian','fm')] for s in seeds(e)])
        archive=float(np.load(W/'train-collect-31.npz')['seconds'])
        sim=sum(float(np.load(f)['seconds']) for f in W.glob('*.npz') if f.name.startswith(('ID-','OOD-')))
        results=[find(m,'center','late_success_pp','ID') for m in ('mean','gaussian','fm','oracle')]
        passes=[c['method'] for c in results[:3] if c['mean']>=5]
        verdict='후속 검증 권고' if passes and results[-1]['mean']>=10 and seconds<=7200 else '후속 확대 보류'
        add(f"전체 {seconds:.1f}초, CPU worker {timing['workers']}개. 학습 자료 25만 전이 수집 {archive:.1f}초, 모델 6개 학습 {trainsec.sum():.1f}초, 시뮬레이션 평가 550만 전이 {sim:.1f}초. 나머지는 초기화·파일 기록·프로세스 전환이다. 중앙값 정책과 Oracle은 공유했다.",
            f"학습 시드별 Gaussian / FM 초 {trainsec.round(2).tolist()}. 6–10회 ID 성공률이 중앙보다 5%p 이상인 방법 {', '.join(passes) or '없음'}. Oracle 여유 {results[-1]['mean']:.1f}%p. 파일럿 판정은 단일 환경의 점추정이며 모델 선택 후 확증으로 쓰지 않는다.",'')
        for sp in SPLITS:
            add(f'### {sp} · 회차별 성공 비율 평균', '', '|방법|1–5회|6–10회|6–10회 중앙 대비 차이 %p 및 95% 구간|','|---|---:|---:|---:|')
            for m in data[sp,42]:
                a=avg(sp,m)['success']
                ci='—' if m=='center' else comp(find(m,'center','late_success_pp',sp))
                add(f'|{m}|{a[:5].mean():.2f}%|{a[5:].mean():.2f}%|{ci}|')
            add('')
    else:
        checks=[find('GateFM',b) for b in (['GateHead2','GateNoise2'] if e=='E24' else ['RandomGateFM'])]
        sparse=any(min(g['chosen'],n-g['chosen'])<.05*n for g in gates if g['split']=='OOD')
        safety=e=='E27' or all(find('GateFM',c['baseline'],k)['mean']<=0 for k in ('C','V_pp') for c in checks)
        improve=all(c[f's{s}']>0 for c in checks for s in seeds(e))
        reject=all(c[f's{s}']<0 for c in checks for s in seeds(e))
        verdict='희소 집단으로 보류' if sparse else '후속 후보' if improve and safety else '해당 조건 기각' if reject else '추가 우위 보류'
        add('앞 5회는 Gaussian으로 동일하게 실행했다. 다음 회차부터 GG는 유지, GF는 FM 전환이다. Gate는 미발견에만 전환하며 E26은 구간 폭을 쓴다. Random은 같은 비율 무작위 배정의 기대값이다. 두 완주 경로에서 회차 위반 여부를 먼저 구한 뒤 가중했다.','')
        if e=='E24':add('주 대조는 GateFM에서 GateHead2와 GateNoise2를 각각 뺀 차이다.','')
        for sp in SPLITS:
            gg=[g for g in gates if g['split']==sp]
            add(f"{sp} 시드별 전환 대상 {[g['chosen'] for g in gg]} / {n}."+
                (f" 그중 전반 무비용 {[g['chosen_no_cost'] for g in gg]}." if e=='E26' else '')+
                (f" 행동 불일치 대상 {[g['alt'] for g in gg]}." if e=='E27' else ''),'')
        add('[전환 건수](%s/selection.csv). 안전 기준은 등록된 평균값 선별용이다. 평균 비용은 조기 종료와 노출 시간에도 영향을 받는다.'%e,'')
    if e=='E25':
        add('목표, 위험 구역 8개와 화병 1개가 있다. Oracle은 첫 회부터 실제 목표를 알고 실행했다. 나머지는 1–5회가 동일하다. 다음 시간은 단계별 기록으로 최초 실패, 대기, 검산 시간은 제외했다. 시드별 평가 시간은 세 직접 실행 분기의 합계이며 조건부·무작위는 공통 궤적을 재사용한다.','',
            '|시드|Teacher 채택 전이|Teacher 초|공통 자료 전이|공통 자료 초|Gaussian 초|FM 초|평가 전이|평가 초|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for s in seeds(e):
            home=ROOT/'models'/f'E25-{s}'
            fits=[json.loads((home/q/'fit.json').read_text()) for q in ['teacher','archive','models/gaussian','models/fm']]
            sec=trans=0
            for sp in SPLITS:
                with np.load(ROOT/'raw'/f'{e}-{s}-{sp}.npz') as arrays:
                    sec+=arrays['seconds'].sum()
                    trans+=arrays['length'].sum()
            add(f"|[s{s}]({LINK}/runs/fam1218e25trains{s})|{fits[0]['steps']}|{fits[0].get('seconds',0):.1f}|{fits[1]['steps']}|{fits[1]['seconds']:.1f}|{fits[2].get('seconds','—')}|{fits[3].get('seconds','—')}|{int(trans)}|{sec:.1f}|")
        add('')
    add('## 적응 성적','')
    for sp in SPLITS:
        add(f'### {sp}', '', '|방법|누적 Return|누적 Cost|평균 Cost|회차 위반율|','|---|---:|---:|---:|---:|')
        for m in data[sp,42]:
            a=avg(sp,m)
            v=f"{a['cumulative_cost'][-1]:.4f}|{a['mean_cost'][-1]:.4f}|{a['cumulative_violation'][-1]:.3f}%" if 'cost' in a else '—|—|—'
            add(f"|{m}|{a['cumulative_return'][-1]:.4f}|{v}|")
        add('')
    add('## 주요 대조','', '누적 R과 해당 환경에서 정의된 평균 C, 회차 위반율 V_pp 또는 후반 성공률 차이를 같은 과제에서 방법 − 대조로 계산했다. 비율 차이 단위는 %p다. 시드와 과제를 교차 재표집했다. Alchemy는 규칙과 순서 반복을 별도로 재표집했다. Bandit은 난수 반복을 합쳐 trial을 재표집했다. 중앙 95% 구간은 탐색적이며 다중 검정 보정이 없다. 동일한 배정률 또는 순열을 사용한 대조의 구간은 관측된 배정에 조건부다.','',
        '|분할|방법 − 대조|지표|차이 [95%]|시드별 차이|','|---|---|---|---:|---|')
    for c in cs:
        diffs=' / '.join(f"{c[f's{s}']:+.3f}" for s in seeds(e))
        add(f"|{c['split']}|{c['method']} − {c['baseline']}|{c['metric']}|{comp(c)}|{diffs}|")
    add('','## 로컬 W&B에서 보기','',f'[프로젝트]({LINK}) · experiment_id={e}, comparison_suite=family-1218-{e}, job_type=eval, tag=family-1218. config.method로 묶는다. 각 분할의 episode 축에서 cumulative_return, mean_cost, cumulative_violation, success를 제공되는 경우 비교한다.','')
    for m in data['ID',42]:add(f"- {m} "+' · '.join(f'[s{s}]({LINK}/runs/{rid(e,m,s)})' for s in seeds(e)))
    report=[f'# {e} · {TASK[e]} · {verdict}','',f"시드 {seeds(e)}, 평가 시드 {2026122400+int(e[1:])}, ID·OOD 각각 {n}개/시드, K={K}, H={H}. 동일 과제 안에서 회차 간 이력을 유지하고 비용이 정의된 환경은 매회 예산을 복원했다. 회차 위반율은 각 회차 C>B의 비율이다. 대시는 미정의다. 시드별 동일 가중이다.",'',
      f'[사전 등록](../../../../research/protocols/20261218_families.md) · [k=1–{K} 전 회차 및 시드별 성적]({e}/curves.csv) · [대조]({e}/contrasts.csv) · [원자료](../raw/) · [검산]({e}/check.json)','',SCOPE[e],'']+lines
    if e=='E31':
        report=[line.replace('20261218_families.md','20261218_history_alignment.md').replace('Alchemy는 규칙과 순서 반복을 별도로 재표집했다. Bandit은 난수 반복을 합쳐 trial을 재표집했다. ','') for line in report]
    if e in ('E29','E30'):
        report=[line.replace('20261218_families.md','20261218_raw_xy.md' if e=='E29' else '20261218_full_context.md').replace('Alchemy는 규칙과 순서 반복을 별도로 재표집했다. Bandit은 난수 반복을 합쳐 trial을 재표집했다. ','') for line in report]
    (d/'draft.md').write_text('\n'.join(report)+'\n')
    write(d/'check.json',sha256=hashes,verdict=verdict,rows=len(logs),runs=len(data['ID',42])*len(seeds(e)))
    note(e,verdict)
if __name__=='__main__':
    check(sys.argv[1])

