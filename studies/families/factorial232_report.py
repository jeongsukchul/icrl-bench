"""Validate training data parity, paired decomposition and publish E232 once."""
from factorial232 import *
import fcntl
import json
import subprocess
import traceback
from matched_report import table,line
from shape_publish import package,report
from commit_report import metrics
from results import curves
from length_finish import pending,publish

def name(m):return m+' [휴리스틱]' if m in ('Null','NullAux','Zero') else m

def job(s,m,kind,rows):
    c=guard()
    tag='Fit'+m if kind=='train' else m
    meta,_=package('E232',LABEL,c['baseline'],tag,s,rows,environment=c['task'],eval_seed=c['eval_seed'],
        trials_per_split=128,K=10,H=20,retained_history=True,protocol_sha=c['protocol'],evaluation_protocol=PROTOCOL.name,
        labels=12800,batch_size=64,assignment=c['sources'][str(s)]['ordered'] if m not in ('DPT','ASTEROID') else 'reference',
        heuristic='zero during training and evaluation' if m in ('Null','NullAux') else 'zero during evaluation' if m=='Zero' else 'no z override')
    meta['name']=f'E232 · {m} · s{s}'
    meta['job_type']=kind
    meta['config'].update(method=m,**{k:c[k] for k in ('comparison_suite','comparison_variable','updates','training_budget')})
    if m in REF:meta['config'].update(updates=0,training_budget='reused',source_experiment='E231' if m=='Zero' else 'E209')
    meta['tags']+=c['tags']
    return meta,rows

def collect(s,m):
    c=guard()
    data={}
    rows=[{'episode':t+1} for t in range(10)]
    for sp in SPLITS:
        with np.load(raw(I,s,m,sp)) as f:d=dict(f)
        assert d['method']==m and d['seed']==s and d['split']==sp and d['eval_seed']==c['eval_seed']
        assert d['protocol']==c['protocol'] and d['action'].shape==(128,10,20) and (d['length']==20).all()
        assert (d['submissions']<=3).all() and (d['potions']<=12).all() and np.isfinite(d['reward']).all()
        np.testing.assert_array_equal(d['success'],(d['step_reward']==15).any(2))
        np.testing.assert_array_equal(d['reward'],d['step_reward'].sum(2))
        ref=control(m if m in REF else 'FM',s,sp)
        for k in ('world','source','stones','pots','action','step_reward','reward','success','length') if m in REF else ('world','source','stones','pots'):
            np.testing.assert_array_equal(d[k],ref[k])
        data[sp]=metrics(d)
        for key,v in curves(data[sp]).items():
            for t,val in enumerate(v):rows[t][sp+'/'+key]=float(val)
        for t,row in enumerate(rows):row[sp+'/episode']=t+1
    jobs=[job(s,m,'eval',rows)]
    if m in FIT:
        folder=modeldir(I,s)
        cov=read(folder/(m+'.coverage'))
        assert cov['assignment']==proof(s)['ordered'] and cov['labels']==12800
        meta=read(folder/(m+'.json'))
        assert meta['protocol']==c['protocol'] and meta['sha']==digest(folder/(m+'.msgpack'))
        assert len(meta['rows'])==10
        for t,row in enumerate(meta['rows']):
            assert row['train/updates']==400*(t+1) and row['train/labels']==12800
            assert (row['train/context_loss']>0)==(m!='Null')
        jobs.append(job(s,m,'train',meta['rows']))
    return jobs,data

def build():
    cfg=guard()
    jobs=[];data={};files=[]
    for s in SEEDS:
        assert proof(s)==cfg['sources'][str(s)]
        for m in ALL:
            records,d=collect(s,m)
            jobs+=records
            for sp in SPLITS:
                files.append(raw(I,s,m,sp))
                data[sp,s,m]=d[sp]
    assert len(set(files))==66 and len(jobs)==42
    idx=np.random.default_rng(cfg['eval_seed']).integers(128,size=(4000,128))
    summary=table('분할|방법|누적 Return|평균 Cost|회차 위반율|회차 성공 %|발견 %')
    episodes=table('분할|방법|회차|Return|Cost|회차 위반율|누적 Return|누적 Cost|평균 Cost|누적 위반율|성공 %|발견 %')
    seeds=table('분할|방법|시드|누적 Return|평균 Cost|위반율|회차 성공 %')
    pairs=table('분할|대조|Δ 누적 Return|과제 95% 구간|시드별 Δ|Δ Cost|Δ 위반율')
    main=pairs[:]
    stats={}
    for sp in SPLITS:
        V={}
        for m in ALL:
            group=[data[sp,s,m] for s in SEEDS]
            v=curves({k:np.concatenate([d[k] for d in group]) for k in group[0]})
            V[m]=np.stack([d['return'].sum(1) for d in group])
            for s,d in zip(SEEDS,group):
                seeds.append(line(sp,name(m),s,d['return'].sum(1).mean(),'—','—',d['success'].mean()))
            summary.append(line(sp,name(m),V[m].mean(),'—','—',v['mean_success'][-1],v['discovered'][-1]))
            for t in range(10):
                episodes.append(line(sp,name(m),t+1,v['return'][t],'—','—',v['cumulative_return'][t],'—','—','—',v['success'][t],v['discovered'][t]))
        def compare(label,delta,key=False):
            lo,hi=np.quantile(delta.mean(0)[idx].mean(1),[.025,.975])
            per=delta.mean(1)
            stats[sp,label]=[delta.mean(),lo,hi,*per]
            row=line(sp,label,delta.mean(),f'[{lo:+.4f}, {hi:+.4f}]',', '.join(f'{v:+.4f}' for v in per),'—','—')
            pairs.append(row)
            if key:main.append(row)
        keys=[('FM','NullAux'),('FM','Zero'),('Zero','NullAux'),('NullAux','Null'),('Aux','Replay'),('Null','Replay'),('NullAux','Aux')]
        for a,b in dict.fromkeys(keys+list(product(ALL,ALL))):
            if a!=b:compare(name(a)+'−'+name(b),V[a]-V[b],(a,b) in keys)
        compare('[휴리스틱] (NullAux−Null)−(Aux−Replay)',V['NullAux']-V['Null']-V['Aux']+V['Replay'],True)
        np.testing.assert_array_equal(V['FM']-V['NullAux'],(V['FM']-V['Zero'])+(V['Zero']-V['NullAux']))
    key='FM−'+name('NullAux')
    v,l,h,*per=stats['ID',key]
    result='독립 검증 후보' if v>=5 and l>0 and min(per)>0 and stats['OOD',key][0]>=-5 else '해당 규모 확대 중단' if h<5 else '보류'
    verdict=f'{result} · ID {key} {v:+.4f} [{l:+.4f}, {h:+.4f}] · 기준 +5'
    for tag,rows in [('summary',summary),('contrasts',pairs),('episodes',episodes),('seeds',seeds)]:
        (D/(tag+'.md')).write_text('\n'.join(rows)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    params=', '.join(f"{name(m)} {read(modeldir(I if m in FIT else 209,52)/(m+'.coverage'))['parameters']:,}" for m in ('Replay','Aux','Null','NullAux','FM'))
    notes=['# E232 · Alchemy에서 학습 시 FM 표본의 가치','',verdict,'',
       '학습 52·53·54, 평가 2026124209, ID·OOD 각 128과제. K10 H20, 회차 간 전체 공개 이력 유지. 비용과 예산은 정의되지 않았다. E209를 본 뒤 설계한 탐색 실험이다.',
       '','DPT는 고정 이력, ASTEROID는 단계별 수집이다. 나머지는 동일한 행동 라벨 12,800개와 순서를 공유한다. 4,000×64 업데이트. Aux는 Replay에 FM 보조 손실만 더했다. E209 기준선과 E231 Zero는 검산 후 재사용했다.',
       '','[훈련 전용 정답 참조] 규칙과 재고를 아는 계획 전문가가 행동을 제공한다. FM 손실은 실제 규칙을 감독한다. [휴리스틱] ASTEROID 수집 첫 단계에서 전문가가 시연했다. [휴리스틱] +15 제출을 회차 성공으로 판정했다. 공개 슬롯 유효성은 공통 행동 제약이다.',
       '','[혼합 · 휴리스틱 포함] [휴리스틱] Null은 학습과 평가 때 z=0을 쓰며 보조 손실이 없다. [휴리스틱] NullAux는 같은 영벡터와 FM 보조 손실을 쓴다. [휴리스틱] Zero는 FM을 학습한 뒤 평가 때만 0을 넣는다. 모두 질의 attention은 유지한다.',
       '',f'총 파라미터 수는 {params}이다. 영벡터를 곱하는 가중치는 입력에 따른 정보를 전달하지 못한다. 보조 손실은 공유 표현과 전역 gradient clipping에도 영향을 준다.',
       '','과제별 시드 평균을 대응 재표집한 4천 회 구간이다. 시드 불확실성과 다중 대조는 미반영이다. 판정은 ID FM−NullAux만 대상으로 하며 작은 차이나 동등성을 확정하지 않는다.',
       '','[전 회차](E232/episodes.md) · [시드별](E232/seeds.md) · [대응 비교](E232/contrasts.md). W&B에서 job_type=eval, config.method 그룹으로 분할별 cumulative_return과 success를 확인한다.','']
    report('E232',notes+summary+['']+main,verdict,files,lambda:jobs)
    return jobs

def watch():
    from finalize import finalize
    complete=set()
    while not (D.parent/'E232.md').exists():
        batch=[]
        for s,m in product(SEEDS,ALL):
            if (s,m) in complete or not all(raw(I,s,m,sp).exists() for sp in SPLITS):continue
            jobs,_=collect(s,m)
            complete.add((s,m))
            batch.extend(j for j in jobs if pending(j))
        if batch:
            try:publish(batch)
            except Exception:traceback.print_exc()
        if len(complete)<33:
            time.sleep(12)
            continue
        jobs=build()
        prompt='Review only. No commands. Critique the registered decision and alternatives in Korean.\n'+PROTOCOL.read_text()+(D/'draft.md').read_text()[:5200]
        try:
            r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=prompt,text=True,capture_output=True,timeout=80)
            (ROOT/'checks/E232-review.err').write_text(r.stderr+('' if not r.returncode else r.stdout))
            if not r.returncode:(ROOT/'checks/E232-review.md').write_text(r.stdout)
        except (OSError,subprocess.TimeoutExpired) as e:print(e)
        try:publish([j for j in jobs if pending(j)])
        except Exception:traceback.print_exc()
        finalize('E232','E232')

if __name__=='__main__':
    with (ROOT/'logs/E232-report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:watch();break
            except Exception:traceback.print_exc();time.sleep(45)
