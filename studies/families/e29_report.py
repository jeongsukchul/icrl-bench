"""Verify standalone group shards and export the prespecified E29 tests."""
from common import *
import hashlib,csv,sys
from results import csvout,outdir,rid,LINK
D=outdir('E29')
GROUPS=('Raw','Bridge','Z')
PAIRS=[('RawF','RawMoment'),('BridgeF','ZF'),('RawF','RawG'),('RawGate','RawG'),('BridgeF','BridgeG'),
       ('ZGate','ZG'),('BridgeGate','BridgeG'),('ZF','ZG'),('RawF','RawTrue'),('BridgeF','BridgeTrue'),('ZF','BridgeTrue')]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def merge():
    timing=[];xy=[];files={}
    for sp in SPLITS:
        for seed in [42,43,44]:
            names=[];results=[];ref=None;model=ROOT/'models'/f'E29-{seed}'
            old=ROOT.parent/'transfer_interventions_1217'
            for group in GROUPS:
                path=ROOT/'pieces'/f'E29-{group}-{seed}-{sp}.npz'
                files[path.name]=digest(path)
                with np.load(path) as z: a=dict(z)
                assert int(a['seed'])==seed and str(a['split'])==sp and int(a['eval_seed'])==2026122429 and str(a['group'])==group
                source=(model/'teacher' if group=='Raw' else old/f'estimator/inputs/goal_s{seed}')
                checks=[digest(source/'policy.msgpack')]
                for h in ('gaussian','fm'):
                    base=old/f'out/inference_{seed}'/h if group=='Z' else model
                    checks.append(digest(base/'models'/h/'model.msgpack'))
                assert list(a['hashes'])==checks
                if ref is not None:
                    for key in ['layout','budget','keys']:np.testing.assert_array_equal(a[key],ref[key])
                else:ref=a
                score=np.stack([a[k] for k in ('reward','cost','length')],axis=1)
                assert list(a['methods'])==[group+code for code in ['G','F','GF','True','Moment'][:{'Raw':5,'Bridge':4,'Z':3}[group]]]
                assert np.isfinite(score).all() and np.isin(score[:,0],[0.,1.]).all()
                np.testing.assert_array_equal(score[0,:,:,:5],score[2,:,:,:5])
                u=a['proposal']
                assert np.isfinite(u).all()
                np.testing.assert_array_equal(u[0,:,:5],u[2,:,:5])
                for i,m in enumerate(a['methods']):
                    timing.append(dict(seed=seed,split=sp,method=m,seconds=a['seconds'][i],steps=int(score[i,2].sum())))
                    if group!='Z':
                        goal=a['layout'][:,0,None,:]
                        pred=u[i]*1.5
                        valid=(np.abs(pred).max(-1)<=1.195001)&(np.linalg.norm(pred,axis=-1)>=.404999)
                        error=np.linalg.norm(np.clip(pred,-1.5,1.5)-goal,axis=-1)
                        if m.endswith('True'):assert error.max()<1e-6
                        for k in range(20):
                            xy.append(dict(seed=seed,split=sp,method=m,episode=k+1,xy_error=error[:,k].mean(),
                            goal_hit=(error[:,k]<=.30).mean(),outside=1.-valid[:,k].mean(),clip=(np.abs(pred[:,k])>1.5).any(-1).mean()))
                gate=score[0,0,:,:5].sum(1)==0
                names.extend([*a['methods'],group+'Gate'])
                results.extend([*score,np.where(gate[None,:,None],score[2],score[0])])
            r,c,l=np.stack(results,axis=1)
            save('E29',seed,sp,names,r,cost=c,length=l,budget=ref['budget'],layout=ref['layout'],keys=ref['keys'])
    write(D/'piece_hashes.json',**files)
    csvout(D/'duration.csv',timing)
    csvout(D/'online_xy.csv',xy)

def diagnostics():
    rows=[]
    for s in [42,43,44]:
        with (D/f'xy-modes-{s}.csv').open() as fp:part=list(csv.DictReader(fp))
        assert len(part)==1640 and all(int(x['seed'])==s for x in part)
        rows.extend(part)
    ls=['# E29 · 고정 이력에서 추정한 XY 분포','',
        'DarkPoint 공통 test 이력 82개에 훈련 시드 42–44를 각각 적용했다. 과제별 유효 길이의 0, 25, 50, 75, 100%에서 512개씩 생성했다. 첫 시점을 분리하고 이후 시점은 그때까지 공개 보상이 양수였는지로 나눴다. 여러 시점이 같은 과제에서 나왔으므로 독립 과제 수와 구분한다. 평가 주행과 별개인 좌표 진단이다.','',
        '분리율은 클립 전 좌표에서 폭 10cm와 15cm의 평활화 모두에 45cm 이상 떨어진 봉우리가 둘 이상이고, 낮은 쪽이 최대 밀도의 30% 이상이며 두 봉우리 사이 최저 밀도가 낮은 쪽의 80% 이하인 비율이다. 유한 표본으로 인해 단봉 Gaussian에서도 거짓 양성이 나온다. 표본을 여러 번 뽑아 같은 봉우리가 재현되는지나 실제 과제의 모드 수까지 보장하지 않는다.','',
        'Moment는 FM16 표본 평균 및 전체 공분산으로 만든 Gaussian이다. HDR은 10cm 평활화에서 90% 최고밀도 영역에 참 목표가 포함된 비율이다. 반경 내는 실제 목표 30cm 내 표본 비율이다. 배치 이탈은 중심 거리 40.5cm 미만 또는 두 좌표 중 절댓값 119.5cm 초과다. 관측과의 양립성 전체를 검사하지는 않는다.','',
        '|시점|추정기|시드당 이력 수|분리율|평균 좌표 오차 m|Energy score m|반경 내|HDR 90%|배치 이탈|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    table=[]
    for g,fn in [('초기',lambda r:int(r['step'])==0),('미발견',lambda r:int(r['step'])>0 and r['found']=='0'),('발견 후',lambda r:r['found']=='1')]:
        for m in ['G','FM16','FM64','Moment']:
            a=[v for v in rows if v['method']==m and fn(v)]
            def avg(k):return np.mean([float(v[k]) for v in a])
            row={k:avg(k) for k in ['stable','mean_error','energy','in_radius','hdr90','outside','clip']}
            assert np.isfinite(list(row.values())).all()
            table.append(dict(phase=g,method=m,steps_per_seed=len(a)//3,**row))
            ls.append(f"|{g}|{m}|{len(a)//3}|{avg('stable'):.2%}|{avg('mean_error'):.3f}|{avg('energy'):.3f}|{avg('in_radius'):.2%}|{avg('hdr90'):.2%}|{avg('outside'):.2%}|")
    ls+=['','사전 지정한 시드 42 test 첫 3개 과제의 표본 지도다. 회색은 해당 시점까지의 공개 경로다. 빨간 별과 원은 검산용 실제 목표와 성공 반경이다.','']
    for i in range(1,4):ls.append(f'![이력 {i}](goal-map-{i}.png)')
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
    add('Raw는 Actor와 두 Critic에 목표 좌표를 직접 연결한다. Bridge는 XY 예측을 기존 Teacher의 encoder로 보낸다. Z는 기존 32차원 추정기를 그대로 쓴다. G와 F는 매회 각각 Gaussian과 FM, GF는 6회부터 FM 고정, Gate는 5회까지 미발견일 때만 6회부터 FM으로 바꾼다. True는 실제 좌표를 준 참조다. Moment는 해당 회차 FM의 별도 표본 256개에서 얻은 평균과 전체 공분산으로 Gaussian 한 개를 추출한다. 주행에 쓰는 가설은 회차당 1개다.','',
        'Raw와 Bridge 사이에는 정책 학습과 이력 분포 차이가 있다. 기존 공통 아카이브에서 추정기를 맞췄고 실시간 이력은 정책에 따라 달라진다. 세 시드는 선별용이고 두 방법의 동등성을 판단하지 않는다.','',
        '[고정 이력 진단과 좌표별 지도](E29/diagnostic.md) · [온라인 좌표](E29/online_xy.csv) · [벽시계 시간과 전이 수](E29/duration.csv) · [사전 검토](../checks/E29-design.md)','')
    return f'RawF와 Moment {status[0]} · BridgeF와 ZF {status[1]}'
if __name__=='__main__':
    if sys.argv[1]=='diag':diagnostics()
    elif sys.argv[1]=='merge':merge()
