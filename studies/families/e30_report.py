"""Verify standalone group shards and export the prespecified E30 tests."""
from common import *
from e30_layout import layout_stats, failures
import hashlib,csv,sys
from results import csvout,outdir,rid,LINK
D=outdir('E30')
GROUPS=('Raw','Bridge','Z')
PAIRS=[('RawF','RawMoment'),('BridgeF','ZF'),('RawF','RawG'),('RawGate','RawG'),('BridgeF','BridgeG'),
       ('ZGate','ZG'),('BridgeGate','BridgeG'),('ZF','ZG'),('RawF','RawTrue'),('BridgeF','BridgeTrue'),('ZF','BridgeTrue'),('RawPerm','RawTrue'),('RawTrue','BridgeTrue')]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def merge():
    timing=[];xy=[];files={}
    with np.load(REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz') as archive:
        seen={a.tobytes() for a in archive['layout'].reshape(-1,18).astype('<f4')}
    # Compare maps regardless of the slot order of the eight identical hazards.
    def map_key(v):
        a=np.asarray(v,dtype='<f4').reshape(9,2)
        return (a[0].tobytes(),*sorted(row.tobytes() for row in a[1:]))
    seen={map_key(np.frombuffer(a,dtype='<f4')) for a in seen}
    audit={}
    for seed in (42,43,44):
        model=ROOT/'models'/f'E30-{seed}'
        for group,home in [('Raw',model/'teacher'),('Encoded',REPO/f'runs/darkpoint_order_1216/raw_s{seed}/teacher')]:
            count=0
            for f in (home/'scenarios').glob('*.json'):
                layouts=json.loads(f.read_text())['layout']
                count+=len(layouts)
                seen.update(map_key(v) for v in layouts)
            assert count>0
            audit[f'{group}-{seed}']=count
        for home in (model,model/'latent'):
            rec=json.loads((home/'labels.json').read_text())
            assert rec['raw_context_sha256']=='2006bb40486fa9640544c81b29eebf1f4e93e1720954fac224ba20a23210d099'
            assert rec['split_sha256']==digest(ROOT.parent/'transfer_interventions_1217/estimator/inputs/split.json')
            for method in ('fm','gaussian'):
                fit=json.loads((home/'models'/method/'fit.json').read_text())
                assert fit['updates']==(814 if seed==44 else 813)
                assert fit['sampled_transitions']==8014774 and fit['teacher_sha256']==rec['teacher_sha256']
    audit['distinct_training_or_archive_maps']=len(seen)
    for sp in SPLITS:
        for seed in [42,43,44]:
            names=[];results=[];ref=None;model=ROOT/'models'/f'E30-{seed}'
            old=REPO/'runs/darkpoint_order_1216'
            for group in GROUPS:
                path=ROOT/'pieces'/f'E30-{group}-{seed}-{sp}.npz'
                files[path.name]=digest(path)
                with np.load(path) as z: a=dict(z)
                assert int(a['seed'])==seed and str(a['split'])==sp and int(a['eval_seed'])==2026122430 and str(a['group'])==group
                source=(model/'teacher' if group=='Raw' else old/f'raw_s{seed}/teacher')
                checks=[digest(source/'policy.msgpack')]
                for h in ('gaussian','fm'):
                    base=model/'latent' if group=='Z' else model
                    checks.append(digest(base/'models'/h/'model.msgpack'))
                assert list(a['hashes'])==checks
                if ref is not None:
                    for key in ['layout','budget','keys']:np.testing.assert_array_equal(a[key],ref[key])
                else:
                    ref=a
                    if seed==42:
                        points={map_key(v) for v in a['layout']}
                        assert len(points)==256 and not seen.intersection(points)
                        seen.update(points)
                        assert not any(u.any() for u in failures(a['layout']).values())
                score=np.stack([a[k] for k in ('reward','cost','length')],axis=1)
                assert list(a['methods'])==[group+code for code in ['G','F','GF','True','Moment','Perm'][:{'Raw':6,'Bridge':4,'Z':3}[group]]]
                assert np.isfinite(score).all() and np.isin(score[:,0],[0.,1.]).all()
                np.testing.assert_array_equal(score[0,:,:,:5],score[2,:,:,:5])
                u=a['proposal']
                assert np.isfinite(u).all() and u.shape==(*score[:,0].shape,32 if group=='Z' else 18)
                np.testing.assert_array_equal(u[0,:,:5],u[2,:,:5])
                for i,m in enumerate(a['methods']):
                    timing.append(dict(seed=seed,split=sp,method=m,seconds=a['seconds'][i],steps=int(score[i,2].sum())))
                    if group!='Z':
                        pred=u[i]*1.5
                        true=a['layout'].reshape(256,1,18)
                        error=np.linalg.norm(np.clip(pred[:,:,:2],-1.5,1.5)-true[:,:,:2],axis=-1)
                        stats=layout_stats(pred,np.broadcast_to(true,pred.shape))
                        if m.endswith(('True','Perm')):
                            assert error.max()<1e-6 and stats['matched'].max()<1e-6
                            if m.endswith('True'):assert stats['slot'].max()<1e-6
                        for k in range(20):
                            xy.append(dict(seed=seed,split=sp,method=m,episode=k+1,goal_error=error[:,k].mean(),
                              goal_hit=(error[:,k]<=.30).mean(),clip=(np.abs(pred[:,k])>1.5).any(-1).mean(),
                              **{name:values.reshape(256,20)[:,k].mean() for name,values in stats.items()}))
                gate=score[0,0,:,:5].sum(1)==0
                names.extend([*a['methods'],group+'Gate'])
                results.extend([*score,np.where(gate[None,:,None],score[2],score[0])])
            r,c,l=np.stack(results,axis=1)
            save('E30',seed,sp,names,r,cost=c,length=l,budget=ref['budget'],layout=ref['layout'],keys=ref['keys'])
    write(D/'audit.json',**audit,held_out_id_and_ood=512,overlap=0)
    write(D/'piece_hashes.json',**files)
    csvout(D/'duration.csv',timing)
    csvout(D/'online_context.csv',xy)

def diagnostics():
    rows=[]
    for s in [42,43,44]:
        with (D/f'context-modes-{s}.csv').open() as fp:part=list(csv.DictReader(fp))
        assert len(part)==1640 and all(int(x['seed'])==s for x in part)
        rows.extend(part)
    ls=['# E30 · 목표와 위험 구역 8개를 함께 생성한 결과','',
        '동일한 보류 이력 82개를 시드 42–44에서 평가했다. 유효 길이의 0, 25, 50, 75, 100%에서 매번 지도 512개를 생성했다. 발견 여부는 그 시점까지 받은 보상으로 구분했다. 같은 이력의 반복 시점을 독립 과제로 세지 않는다. 이 결과는 오프라인 진단이다.','',
        '모든 지표는 클립 전 물리 좌표 기준이다. 위험 구역 오차는 번호대로 비교한 거리와 Hungarian 할당을 거친 최소 평균 거리를 함께 표시한다. Energy score는 원래 18차원 순서에서 정답까지의 평균 거리에서 표본 간 평균 거리의 절반을 뺀 값이다. 작을수록 좋다. Moment는 FM16의 평균과 전체 공분산에 맞춘 Gaussian이다.','',
        '유효 지도는 목표와 위험 구역 모두 경계·원점 간격·상호 간격 조건을 만족한다. 유효해도 관측과 양립하지 않을 수 있다. 번호만 다른 지도는 같은 물리 배치다. 생성 순서에 따른 분포 차이가 있을 수 있다.','',
        '|시점|추정기|시드당 시점|목표 오차 m|위험 순서 m|위험 매칭 m|18D Energy m|유효 지도|위험 간격 위반|목표와 위험 간격 위반|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    table=[]
    for g,fn in [('초기',lambda r:int(r['step'])==0),('미발견',lambda r:int(r['step'])>0 and r['found']=='0'),('발견 후',lambda r:r['found']=='1')]:
        for m in ['G','FM16','FM64','Moment']:
            a=[v for v in rows if v['method']==m and fn(v)]
            def avg(k):return np.mean([float(v[k]) for v in a])
            row={k:avg(k) for k in ['stable','mean_error','energy','in_radius','hdr90','invalid','clip','draw_error','slot','matched','goal_invalid','hazard_invalid','goal_overlap','hazard_overlap']}
            assert np.isfinite(list(row.values())).all()
            table.append(dict(phase=g,method=m,steps_per_seed=len(a)//3,**row))
            ls.append(f"|{g}|{m}|{len(a)//3}|{avg('draw_error'):.3f}|{avg('slot'):.3f}|{avg('matched'):.3f}|{avg('energy'):.3f}|{1-avg('invalid'):.3%}|{avg('hazard_overlap'):.2%}|{avg('goal_overlap'):.2%}|")
    ls+=['','## 목표 좌표만 따로 본 분포','',
        '10cm·15cm 두 평활화 폭에서 모두 45cm 이상 떨어진 봉우리가 둘 이상이며 낮은 쪽 높이가 최대의 30% 이상이고 사이의 계곡이 낮은 쪽의 80% 이하일 때 분리로 집계했다. 유한한 표본에서는 단봉 Gaussian에서도 양성이 나올 수 있다. 목표 주변 분포만으로 전체 지도의 다봉성을 판정할 수 없다.','',
        '|시점|추정기|분리율|평균 위치 오차 m|30cm 내|목표 90% HDR 포함률|목표 배치 위반|지도 중 클립 발생|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for v in table:
        ls.append(f"|{v['phase']}|{v['method']}|{v['stable']:.2%}|{v['mean_error']:.3f}|{v['in_radius']:.2%}|{v['hdr90']:.2%}|{v['goal_invalid']:.2%}|{v['clip']:.2%}|")
    ls+=['','[이력과 정답 지도의 짝을 바꾼 추가 분석](pairing.md)','','사전 지정한 시드 42 test 첫 3개 과제다. 마름모와 주황색 X 8개가 하나의 공동 표본이다. 점들은 512개 표본의 목표, 별과 갈색 원들은 실제 배치, 회색은 공개 경로다. 그림은 경기장 범위만 표시한다.','']
    for i in range(1,4):ls.append(f'![이력 {i}](context-map-{i}.png)')
    csvout(D/'diagnostic-summary.csv',table)
    (D/'diagnostic.md').write_text('\n'.join(ls)+'\n')
    print('\n'.join(ls[10:22]))

def decision(find,add):
    status=[]
    for m,base in PAIRS[:2]:
        row=find(m,base)
        yes=row['mean']>=.5 and all(row[f's{s}']>0 for s in [42,43,44]) and all(find(m,base,t)['mean']<=0 for t in ('C','V_pp')) and find(m,base,'R','ID')['mean']>=-.5
        label='재현 후보' if yes else '등록 효과 크기 기각' if row['high']<.5 else '보류'
        status.append(label)
        add(f"**{m} − {base}** {label}. OOD 누적 Return 차이 {row['mean']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}], 평균 Cost 차이 {find(m,base,'C')['mean']:+.3f}, 회차 위반율 차이 {find(m,base,'V_pp')['mean']:+.3f}%p.",'')
    add('Raw는 Actor와 두 Critic에 18개 좌표를 직접 연결한다. Perm은 실제 배치에서 위험 구역 번호만 바꾼다. Bridge는 18차원 예측을 기존 Teacher의 encoder로 보낸다. Z는 같은 Teacher의 32차원 코드를 예측하도록 이번에 학습했다. G와 F는 매회 각각 Gaussian과 FM, GF는 6회부터 FM 고정, Gate는 5회까지 미발견일 때만 6회부터 FM으로 바꾼다. True는 실제 좌표를 준 참조다. Moment는 해당 회차 FM의 별도 표본 256개에서 얻은 평균과 전체 공분산으로 Gaussian 한 개를 추출한다. 주행에 쓰는 가설은 회차당 1개다.','',
        'Raw와 Bridge 사이에는 정책 학습과 이력 분포 차이가 있다. 기존 공통 아카이브에서 추정기를 맞췄고 실시간 이력은 정책에 따라 달라진다. 세 시드는 선별용이고 두 방법의 동등성을 판단하지 않는다.','',
        '[방법과 오프라인 해석](E30/interpretation.md) · [고정 이력 진단과 전체 지도](E30/diagnostic.md) · [이력과 정답 지도 교환](E30/pairing.md) · [주행 중 배치 진단](E30/online_context.csv) · [훈련·평가 지도 중복 확인](E30/audit.json) · [벽시계 시간과 전이 수](E30/duration.csv) · [사전 검토](../checks/E30-design.md)','')
    return f'RawF와 Moment {status[0]} · BridgeF와 ZF {status[1]}'
if __name__=='__main__':
    if sys.argv[1]=='diag':diagnostics()
    elif sys.argv[1]=='merge':merge()
