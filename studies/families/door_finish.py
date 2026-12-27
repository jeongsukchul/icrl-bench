"""Verify E235 independent trials. No pseudo-episodes or invented reward."""
from door235 import *
import subprocess,traceback
from shape_publish import package,report
from door_pipeline import log
from door_data import dataset
def check(name,s,i):
    row=json.loads(dst(name,s,i).read_text())
    assert (row['method'],row['seed'],row['eval_seed'])==(name,s,ES+i)
    assert (row['split'],row['obj'],row['trial'])==CASES[i]
    assert 0<=row['contacts']<=row['attempts']<=20
    assert np.isfinite(row['opening'])
    assert row['success']==(row['opening']>.9)
    assert row['success'] or row['attempts']==20
    return row
def paired(delta):
    groups=np.array([o.split('_')[0] for sp,o,_ in CASES if sp=='OOD'])
    units=np.unique(groups)
    assert len(units)==6 and delta.shape==(3,len(groups))
    sums=np.array([delta[:,groups==u].sum() for u in units])
    den=np.array([3*(groups==u).sum() for u in units])
    ix=np.random.default_rng(ES).integers(0,len(units),(10000,len(units)))
    lo,hi=np.quantile(sums[ix].sum(1)/den[ix].sum(1),[.025,.975])
    mean=delta.mean()
    verdict='후속 독립 검증 후보' if mean>=.05 and min(delta.mean(1))>0 and lo>0 else ('실용 개선 가설 중단' if hi<.05 else '보류')
    return verdict,f'{mean*100:+.2f}%p, 원본 물체 단위 95% 구간 [{lo*100:+.2f}, {hi*100:+.2f}]%p'
def entry(name,s,rows,kind='eval'):
    meta,_=package('E235','Ambiguous Door','ASTEROID',name,s,rows,environment='AmbiguousDoor',eval_seed=ES,K=1,H=20,
        trials=5,reference=name in REFS,ID_assets=12,OOD_assets=34,history='all contacts within trial')
    meta['job_type']=kind
    if kind=='train':meta['id']+='train'
    meta['config'].update(comparison_suite='door235',training_budget='SCOUT pretrained' if name in REFS else '3072 labels, 900 updates per module',updates=0 if name in REFS else 900)
    return meta,rows
def training():
    entries=[]
    for s in SEEDS:
        for block in ('shared0','demo1','demo2','student1','student2'):
            with np.load(dataset(s,block)) as d:
                assert len(d['n'])==1024 and (d['n']<20).all() and (d['n']>=0).all()
                assert set(d['objects']).issubset(TRAIN) and set(SPLITS['ID']).issubset(d['objects'])
                assert all(np.isfinite(d[k]).all() for k in ('x','h','n','z','a'))
        for name in (*METHODS[:-1],'Controller','Evidence'):
            assert (M/f's{s}-{name}.pt').is_file()
            files=sorted(M.glob(f's{s}-{name}-*.json'))
            values=[l for f in files for l in json.loads(f.read_text())['loss']]
            assert len(values)==900 and np.isfinite(values).all()
            entries.append(entry(name,s,[{'update':i+1,'train/loss':l} for i,l in enumerate(values)],'train'))
    return entries
def finish():
    manifest=json.loads((D/'manifest.json').read_text())
    assert manifest['protocol_sha256']==hashlib.sha256((D/'registered.md').read_bytes()).hexdigest()
    assert manifest['cases']==[list(v) for v in CASES]
    assert len(list(RAW.glob('*.json')))==manifest['expected']
    records=[];entries=[];data={}
    for name in METHODS+REFS:
        for s in (SEEDS if name in METHODS else (0,)):
            records_s=[check(name,s,i) for i in range(len(CASES))]
            records.extend(records_s)
            rows=[dict(attempt=j) for j in range(1,21)]
            for split in SPLITS:
                rr=[x for x in records_s if x['split']==split]
                times=np.array([x['attempts'] for x in rr])
                hit=np.array([x['success'] for x in rr])[:,None] & (times[:,None]<=np.arange(1,21))
                angle=np.array([x['opening'] for x in rr])
                data[name,s,split]=(hit.astype(float),times,angle)
                for j,row in enumerate(rows):row[split+'/success_by_attempt']=float(hit[:,j].mean())
                rows[-1].update({split+'/mean_attempts':float(times.mean()),split+'/final_opening':float(angle.mean())})
            entries.append(entry(name,s,rows))
    entries+=training()
    raw=ROOT/'raw/E235-trials.json'
    write(raw,records)
    def stats(name,sp,k=0):
        return np.stack([data[name,s,sp][k] for s in (SEEDS if name in METHODS else (0,))])
    delta=(stats('FMVerify','OOD')-stats('FM','OOD'))[:,:,-1]
    verdict,effect=paired(delta)
    labels=['전 방법 [혼합 · 휴리스틱 포함]. [정답 참조] 실행기에 대상 링크 segmentation, 관측 피드백에 시뮬레이터 관절 변위로 계산한 흐름 사용.',
        '[휴리스틱] 접촉 후보를 대상 표면 최근접 점으로 옮긴다. 대상 점이 없으면 전체 점을 쓴다. [휴리스틱] 매 시도 그리퍼 초기화 후 첫 접촉 가능점에 0.2m에서 접근, 흡착 후 정규화 방향으로 속도 0.4로 100틱 당긴다.',
        '[휴리스틱] SCOUT은 혼합 가중치 내림차순으로 접촉을 시도한다. 외부 체크포인트 한 개로 학습량과 후보 수가 다르다. HAVE 가중치는 [미확인].',
        '[휴리스틱] Student는 좌표 통계와 고정 푸리에 특징, 과거 변위 통계를 사용한다. [휴리스틱] FM은 4개 중 첫 표본, FMVerify는 과거 접촉의 변위 예측 제곱오차가 가장 작은 표본을 선택한다. 빈 이력은 동일 첫 표본이다. 제어기 입력과 물리 실행은 한 개다.',
        '[휴리스틱 · 학습 전용] 전문가가 [정답 참조] 링크 최대 변위점과 방향을 라벨링한다. 첫 순회 물체당 최대 7개 지도. 추정기에는 학습 시 관절 변환 정답을 제공한다. DPT는 고정 전문가 이력, ASTEROID는 2회 Student 재수집, DPTReplay 및 추정기는 동일 ASTEROID 이력. 3072개 지도, 모듈별 900회 갱신.',
        'K=1 H=20, 매 시행 접촉 이력 유지, 시행 간 초기화. 학습 42·43·44, 평가 2026124235–2026124464. ID 12개×5, OOD 34개×5. 90% 초과 성공. 접촉 실패도 시도에 포함한다. 환경 Return·Cost·예산·위반율은 정의되지 않는다.',
        '[실행 정정](E235/amendment.md) 후 동일 실행기로 재시작했다. 외부 논문 수치와 직접 비교할 수 없다.']
    lines=['# E235 · Ambiguous Door','',f'**{verdict}** · OOD FMVerify − FM {effect}. 시드별 '+', '.join(f'{x*100:+.2f}%p' for x in delta.mean(1))+'.',
        '원본 물체 6개에 대한 짝 부트스트랩 10000회. 훈련 시드 불확실성은 구간에 포함되지 않는다.','[전체 시도 및 시드별 차이](E235/episodes.md) · [시행별 원자료](../raw/E235-trials.json)','',*labels]
    detailed=['# E235 · 시도별 누적 성공률','',*labels]
    for split in SPLITS:
        lines+=['',f'## {split}','','|방법|20회 내 성공률|평균 시도 수|마지막 개방 비율|Δ DPT (%p)|Δ ASTEROID (%p)|','|---|---:|---:|---:|---:|---:|']
        detailed+=['',f'## {split}','','|방법|시드|Δ DPT (%p)|Δ ASTEROID (%p)|'+'|'.join(map(str,range(1,21)))+'|','|---|---|'+'---:|'*22]
        for name in METHODS+REFS:
            h=stats(name,split)
            diffs=[100*(h[:,:,-1]-stats(m,split)[:,:,-1]).mean(1) for m in ('DPT','ASTEROID')]
            lines.append(f'|{name}|{h[:,:,-1].mean():.2%}|{stats(name,split,1).mean():.2f}|{stats(name,split,2).mean():.3f}|{diffs[0].mean():+.2f}|{diffs[1].mean():+.2f}|')
            for j,row in enumerate(h):
                key=SEEDS[j] if name in METHODS else '외부'
                ds=[x[j] if name in METHODS else x.mean() for x in diffs]
                detailed.append(f'|{name}|{key}|{ds[0]:+.2f}|{ds[1]:+.2f}|'+'|'.join(f'{x:.2%}' for x in row.mean(0))+'|')
    lines+=['','외부 참조 차이는 동일 시행에서 Student 3시드 평균을 차감했다. W&B eval은 attempt 대비 ID/success_by_attempt 및 OOD/success_by_attempt, train은 update 대비 train/loss를 사용한다.']
    (D/'episodes.md').write_text('\n'.join(detailed)+'\n')
    write(D/'entries.json',entries)
    report('E235',lines,verdict,[raw],lambda:entries)
    return verdict,effect
def sync():
    from length_finish import publish,pending
    entries=json.loads((D/'entries.json').read_text())
    publish([x for x in entries if pending(x)])
def main():
    verdict,effect=finish()
    log('checks passed '+verdict+' '+effect)
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=150,check=True)
    except Exception:traceback.print_exc()
    from finalize import finalize
    finalize('E235','E235')
    log('report published, independent review pending')
if __name__=='__main__':
    if sys.argv[1:]==['sync']:sync()
    else:main()
