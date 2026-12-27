"""Aggregate E32 by task first. Paired resampling across tasks and encoder seeds."""
import csv
import hashlib
import json
import sys
import numpy as np
from common import ROOT,REPO,note,write
from results import csvout,rid,LINK
from e32_queries import ES,SIGNALS,LAGS,category,inside
D=ROOT/'reports/E32'
SEEDS=(42,43,44)
METHODS={'G':'Gaussian','F':'FM'}
ARCHIVE=REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def masks(signal,q,xy,frames,first):
    out={s:category(q,s) for s in LAGS}
    if signal=='hazard':
        gap=np.linalg.norm(xy[:,0]-xy[:,1],axis=-1)
        out['near_pair']=out['five_plus']&(gap<=.40)
        old=np.zeros(len(q),bool)
        for ix in np.where(out['five_plus'])[0]:
            i,k=q[ix,:2]
            recent=frames[i,first[i,k-4]+1:first[i,k]+1,30:32]*1.5
            old[ix]=(np.square(recent-xy[ix,0]).sum(1)>.4**2).all()
        out['no_revisit']=old
    for k in range(20):out[f'k{k+1}']=q[:,1]==k
    return out

def collect():
    data={}
    checks={}
    for seed in SEEDS:
        path=ROOT/f'raw/E32-{seed}.npz'
        checks[path.name]=sha(path)
        with np.load(path) as p:data[seed]=dict(p)
        assert int(data[seed]['seed'])==seed
        for tag,method in METHODS.items():
            f=ROOT/f'models/E30-{seed}/models/{method.lower()}/model.msgpack'
            assert sha(f)==str(data[seed][tag+'_sha'])
    top=data[42]
    labels=list(top['metrics'])
    test=top['test']
    np.testing.assert_array_equal(test,json.loads((ROOT.parent/'transfer_interventions_1217/estimator/inputs/split.json').read_text())['test'])
    assert len(set(test))==82
    with np.load(ARCHIVE) as a:
        frames=a['frames']
        start=np.nonzero(a['valid']&(frames[:,:,25]==0))[1].reshape(len(frames),20)
        layout=a['layout']
    rows=[];stats=[];intervals=[]
    for name in SIGNALS:
        q=top[name+'_q']
        xy=top[name+'_xy']
        i,k,j,p,n=q.T
        assert (np.isin(i,test)).all() and (k>j).all() and (np.maximum(p,n)<=start[i,k]-2).all()
        np.testing.assert_array_equal(xy,1.5*frames[i[:,None],q[:,3:],30:32])
        oracle=inside(layout[i,None],xy,name)
        assert oracle[:,0].all() and not oracle[:,1].any()
        # Directly checking membership in the stored positive point list is the memory ceiling.
        for t,ep,pt,no in q[:,[0,1,3,4]]:
            past=frames[t,1:start[t,ep]-1]
            mem=past[past[:,28 if name=='hazard' else 27]==(5 if name=='hazard' else 1),30:32]
            assert (mem==frames[t,pt,30:32]).all(1).any() and not (mem==frames[t,no,30:32]).all(1).any()
        for raw in data.values():
            for key in [name+'_q',name+'_xy','metrics','test']:np.testing.assert_array_equal(raw[key],top[key])
            for tag in METHODS:
                val=raw[tag+'_'+name]
                assert np.isfinite(val).all() and (val>=0).all() and (val<=1).all()
                np.testing.assert_allclose(val[10],(val[8]+val[9])/2)
                np.testing.assert_allclose(val[15],(val[13]+val[14])/2)
        for lag,mask in masks(name,q,xy,frames,start).items():
            if not mask.any():continue
            tasks,index,count=np.unique(i[mask],return_inverse=True,return_counts=True)
            for tag,method in METHODS.items():
                allvals=[]
                for seed in SEEDS:
                    val=data[seed][tag+'_'+name][:,mask]
                    arr=np.stack([np.bincount(index,weights=v)/count for v in val],1)*100
                    allvals.append(arr)
                    rows.append(dict(signal=name,lag=lag,method=method,seed=seed,tasks=len(tasks),
                                     pairs=int(mask.sum()),**dict(zip(labels,arr.mean(0)))))
                values=np.stack(allvals)
                meta=dict(signal=name,lag=lag,method=method,tasks=len(tasks),pairs=int(mask.sum()))
                stats.append(dict(**meta,**dict(zip(labels,values.mean((0,1))))))
                if lag.startswith('k'):continue
                def col(k):return values[:,:,labels.index(k)]
                extra={'joint_minus_xy':col('joint')-col('xy'),'joint_minus_e':col('joint')-col('e'),
                       'joint_minus_swap':col('joint')-col('both_swap'),'joint_minus_ranking':col('joint')-col('ranking'),
                       'ranking_minus_other':col('ranking')-col('other_ranking'),
                       'miss_minus_other':col('miss')-col('other_miss')}
                x=np.concatenate([values,np.stack(list(extra.values()),axis=-1)],-1)
                rng=np.random.default_rng(ES)
                sw=rng.multinomial(3,[1/3]*3,size=2000)/3
                tw=rng.multinomial(len(tasks),np.full(len(tasks),1/len(tasks)),size=2000)/len(tasks)
                means=np.einsum('rs,rt,stm->rm',sw,tw,x,optimize=True)
                ci=np.quantile(means,[.025,.975],axis=0)
                for label,v,l,h in zip(labels+list(extra),x.mean(1).T,*ci):
                    intervals.append(dict(**meta,metric=label,mean=v.mean(),lower=l,upper=h,s42=v[0],s43=v[1],s44=v[2]))
    csvout(D/'by_seed.csv',rows)
    csvout(D/'metrics.csv',stats)
    csvout(D/'intervals.csv',intervals)
    write(D/'checksums.json',**checks)
    for r in stats:
        if r['lag'] in ('five_plus','no_revisit','near_pair','all'):
            print(*[r[k] if isinstance(r[k],(int,str)) else round(r[k],2) for k in r])

if __name__=='__main__' and sys.argv[1]=='check':collect()

def read_csv(name):
    with (D/name).open() as f:return list(csv.DictReader(f))

def jobs32():
    data=read_csv('by_seed.csv')
    for method in METHODS.values():
        for seed in SEEDS:
            logs=[dict(episode=k) for k in range(1,21)]
            for r in data:
                if r['method']!=method or int(r['seed'])!=seed or not r['lag'].startswith('k'): continue
                out=logs[int(r['lag'][1:])-1]
                for field,v in r.items():
                    if field not in ('signal','method','seed','lag'):
                        key=field if field in ('pairs','tasks') else field+'_pct'
                        out[r['signal']+'/'+key]=float(v)
            for row in logs:
                for signal in SIGNALS:
                    for n in ('tasks','pairs'):row.setdefault(signal+'/'+n,0)
            config=dict(experiment_id='E32',comparison_suite='family-1218-E32',comparison_variable='method',
                        baseline='Gaussian',method=method,task='DarkPoint',seed=seed,eval_seed=ES,
                        retained_history=True,K=20,H=75,attempt=1,trials=82,cohort='reused held-out histories',
                        training_budget='frozen encoders, readouts only 1200 minibatches, zero env steps',
                        maps_per_history=128,units='percent',data_sha256=hashlib.sha256(json.dumps(logs,sort_keys=True).encode()).hexdigest())
            meta=dict(id=rid('E32',method,seed),name=f'E32 · {method} · s{seed}',job_type='diagnostic',
                      group='E32 · DarkPoint observed memory',config=config,
                      tags=['family-1218','observed-memory','icrl-comparison','E32',method])
            yield meta,logs

def upload():
    import publish as wb
    wb.ROOT=ROOT
    wb.DEST=ROOT/'reports/wandb'
    client=wb.connect()
    client[0].require('core')
    for meta,rows in jobs32():wb.publish(client,meta,rows)

if __name__=='__main__' and sys.argv[1]=='upload':upload()

def judgement(r):
    if int(r['tasks'])<30:return '과제 부족'
    val=lambda k: float(r[k])
    if val('miss')<20:return '양성 누락 개선 보류'
    if val('joint')>=80 and val('joint')-max(val('xy'),val('both_swap'))>=5:
        return '출력 일관성 B 검토'
    if val('joint')<80 and val('e')<80:return '기억 A 검토'
    return '대조 기준 미충족으로 A·B 보류'

def report():
    data=read_csv('metrics.csv')
    by={(r['signal'],r['lag'],r['method']):r for r in data}
    def get(signal,lag,m):return by[signal,lag,m]
    def tab(r,fields):
        return '|'.join(f"{float(r[k]):.2f}" for k in fields.split())
    main=[get('hazard','five_plus',m) for m in METHODS.values()]
    status=list(map(judgement,main))
    verdict=status[0] if status[0]==status[1] else '추정기 간 충돌로 보류'
    intro=[f'# E32 · 관측한 위치의 기억과 생성 지도 · {verdict}','',
           '오프라인 진단이다. 학습 시드 42·43·44의 기존 Gaussian과 FM을 고정했다. E05의 저장 이력을 E31과 동일한 648개 훈련, 82개 검증, 82개 평가로 나눴다. 진단 난수 2026122432, K=20, H=75, 회차 간 이력 유지. 판독기만 적합했으며 새 주행, OOD, Return, Cost, 예산 위반율 측정은 없다.','',
           '[등록 기준](../../../../research/protocols/20261218_observed_memory.md) · [전 회차 표](E32/episodes.md) · [시드별 결과](E32/by_seed.csv) · [전체 지표](E32/metrics.csv) · [대조와 구간](E32/intervals.csv) · [검산](E32/check.json)','',
           '## 사전 기준 판정','',
           '5회 이상 지난 같은 회차의 양성·음성 쌍에서 두 위치 중 양성을 더 높게 평가한 비율을 측정했다. 동점은 0.5점이다. 과제별로 평균한 뒤 과제와 세 시드에 동일한 가중치를 줬다. 단위는 %이며 차이는 %p다. 주 비교는 위험 구역이다.','']
    for r,label in zip(main,status):
        intro+= [f"- {r['method']} · {label}. 이력과 요약을 합친 점수 {float(r['joint']):.2f}%, 위치 단독 대비 {float(r['joint'])-float(r['xy']):+.2f}%p, 타 과제 교환 대비 {float(r['joint'])-float(r['both_swap']):+.2f}%p."]
    intro+=['','이력과 요약을 합친 점수는 80% 이상이지만 위치 단독과 타 과제 교환을 각각 5%p 넘지 못했다. 따라서 높은 점수를 과제 고유 기억의 근거로 쓰기 어렵다. 미검출이 망각을 입증하지도 않는다.','',
            '## A · 이력 판독','',
            '위치만 쓰는 판독기에도 동일한 공간 기저를 제공했다. e는 기존 8차원 증거이고 h는 Transformer의 64차원 출력이다. 교환은 같은 회차의 다른 과제 표현을 넣었다. 마지막 열은 훈련 때부터 교환했다. 위치별 보상·비용을 저장한 원시 기록에서 직접 찾으면 100%다.','',
            '|5회 이상|모델|과제 / 쌍|위치|위치+e|위치+h|위치+h+e|h 교환|e 교환|둘 교환|훈련부터 교환|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for signal,title in zip(SIGNALS,['위험','목표']):
        for m in METHODS.values():
            r=get(signal,'five_plus',m)
            intro.append(f"|{title}|{m}|{r['tasks']} / {r['pairs']}|{tab(r,'xy e h joint h_swap e_swap both_swap train_swap')}|")
    intro+=['','## B · 같은 위치에 대한 생성 지도의 일관성','',
            '회차 시작마다 지도 128개를 생성했다. 각 지도에서 양성 위치가 해당 영역 밖이면 누락이고 음성 위치가 안이면 오탐이다. 순위는 128개 중 각 위치를 포함한 비율로 두 위치를 비교한다. 동시 만족은 두 조건을 한 표본에서 모두 맞힌 비율이다. 타 과제는 같은 시점·다른 과제의 생성 지도다.','',
            '|5회 이상|모델|누락|오탐|동시 만족|순위|타 과제 누락|타 과제 오탐|타 과제 순위|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for signal,title in zip(SIGNALS,['위험','목표']):
        for m in METHODS.values():
            intro.append(f"|{title}|{m}|{tab(get(signal,'five_plus',m),'miss false_alarm both_correct ranking other_miss other_false_alarm other_ranking')}|")
    intro+=['','## 위험 위치 대조의 불확실성','',
            '시드와 테스트 과제를 교차 재표집한 탐색적 95% 구간이다. 쌍 수와 지도 표본 수는 독립적인 반복 수로 쓰지 않았다.','',
            '|차이 %p|모델|평균 [95%]|s42|s43|s44|','|---|---|---:|---:|---:|---:|']
    aliases={'joint_minus_xy':'h+e − 위치','joint_minus_e':'h+e − e','joint_minus_swap':'h+e − 둘 교환',
             'ranking_minus_other':'지도 순위 − 타 과제','miss_minus_other':'누락 − 타 과제'}
    for r in read_csv('intervals.csv'):
        if r['signal']=='hazard' and r['lag']=='five_plus' and r['metric'] in aliases:
            intro.append(f"|{aliases[r['metric']]}|{r['method']}|{float(r['mean']):+.2f} [{float(r['lower']):+.2f}, {float(r['upper']):+.2f}]|{tab(r,'s42 s43 s44')}|")
    def table(groups):
        lines=['|신호|시점|모델|과제 / 쌍|위치|위치+e|위치+h|위치+h+e|지도 누락|오탐|순위|타 과제 순위|',
               '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for signal,title in zip(SIGNALS,('위험','목표')):
            for lag,name in groups:
                if signal=='goal' and lag in ('near_pair','no_revisit'):continue
                for m in METHODS.values():
                    r=by.get((signal,lag,m))
                    value=f"{r['tasks']} / {r['pairs']}|"+tab(r,'xy e h joint miss false_alarm ranking other_ranking') if r else '0 / 0|'+'—|'*7+'—'
                    lines.append(f"|{title}|{name}|{m}|{value}|")
        return lines
    intro+=['','## 지연과 위치 편향','',
            '지연은 질의 대상 회차 이후 지난 회차 수다. 5+ 미재방문은 최근 4회 공개 위치가 양성 위치 반경 0.4m에 들어오지 않은 경우다. 중간 물리 상태의 재방문은 배제할 수 없다. 5+ 근거리는 양성과 음성 거리 0.4m 이하이다. 목표는 위치가 고정되어 지연을 마지막 발견 이후 기억 시간으로 해석할 수 없다.','']
    intro+=table([('one','1'),('two_four','2–4'),('five_plus','5+'),('near_pair','5+ 근거리'),('no_revisit','5+ 미재방문')])
    intro+=['','## 자료와 한계','',
            '한 행동에서 최대 다섯 번 비용을 더한다. 위치 감독은 비용 5와 0만, 목표는 보상 1과 0을 사용했다. 최근 두 피드백은 제외했다. 양성·음성 위치가 함께 있는 회차에서만 한 쌍을 뽑았다. 주행 중 충돌률을 뜻하지 않는다. 이력은 동결 정책을 다시 실행해 얻은 데이터가 아니므로 분포 변화와 실제 행동 개선은 미확인이다. 판독기의 한계, 위치 분포, 과제 교환으로 생기는 입력 변화가 남는다. [설계 검토](../checks/E32-design.md).','',
            '## 로컬 W&B','',f'[프로젝트]({LINK})에서 experiment_id=E32, comparison_suite=family-1218-E32, job_type=diagnostic을 선택하고 method로 묶는다. episode를 가로축에 두고 hazard/joint_pct, hazard/xy_pct, hazard/miss_pct, hazard/ranking_pct, hazard/other_ranking_pct와 같은 goal 지표를 비교한다.','']
    for m in METHODS.values():
        intro.append(m+' · '+' · '.join(f'[s{s}]({LINK}/runs/{rid("E32",m,s)})' for s in SEEDS))
    (D/'draft.md').write_text('\n'.join(intro)+'\n')
    (D/'episodes.md').write_text('\n'.join(['# E32 · 각 회차 시작 시점까지의 과거 위치 진단','',
        '회차에 도달할 때까지 나온 모든 유효 쌍을 과제별로 평균했다. 단위는 %다. 대시는 유효 쌍 없음이다. [판정](../E32.md)','']+
        table([(f'k{i}',str(i)) for i in range(1,21)]))+'\n')
    write(D/'check.json',verdict=verdict,sha256=json.loads((D/'checksums.json').read_text()),runs=6,
          splits=[648,82,82],seed_checks=list(SEEDS),diagnostic_seed=ES,steps=0)
if __name__=='__main__' and sys.argv[1]=='report':report()
