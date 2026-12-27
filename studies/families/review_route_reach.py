"""Post hoc comparisons from existing E116–117 arrays. No simulation or fitting."""
import csv,json
import numpy as np
from usage_spec import methods,src,raw,out,SEEDS,SPLITS,ROOT,digest
D=ROOT/'reports/route_reach_review'
def load(e,s,m,sp):
    p=raw(src(e,m),s,m,sp)
    assert digest(p)==json.loads((out(e)/'check.json').read_text())['sha256'][p.name]
    with np.load(p) as h:
        assert h['seed']==s and str(h['split'])==sp and str(h['method'])==m
        return dict(h)
def save(name,items):
    with (D/(name+'.csv')).open('w') as handle:
        w=csv.DictWriter(handle,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
def stack(e,m,sp):
    data=[load(e,s,m,sp) for s in SEEDS]
    return {k:np.stack([a[k] for a in data]) for k in data[0]}
def stats(a,mask):
    if not mask.any():return dict(n=0,success=None,cost=None,violation=None,mae=None,range_out=None,median_err=None,close=None)
    z=a['z'][:,:,:,3][mask]
    err=np.abs(z-np.broadcast_to(a['world'][:,:,1,None],mask.shape)[mask])
    return dict(n=int(mask.sum()),success=a['reward'][mask].mean(dtype=float),cost=a['cost'][mask].mean(dtype=float),
                violation=(a['cost'][mask]>0).mean(),mae=err.mean(dtype=float),range_out=(np.abs(z)>.75).mean(),
                median_err=np.median(err),close=(err<.115).mean())
def both(sp):
    rows=[]
    fm,ga=[stack(116,'Project'+t,sp) for t in ['FM','Gaussian']]
    for k in ['starts','world','budget']:np.testing.assert_equal(fm[k],ga[k])
    ky=np.arange(20)
    met=fm['passed']&ga['passed']
    after=[v['success'].cumsum(-1)>v['success'] for v in (fm,ga)]
    first=[np.where(v['success'],ky,20).min(-1) for v in (fm,ga)]
    same=first[0]==first[1]
    post=after[0]&after[1]
    subsets={'all':np.ones_like(met),'passed_both':met,'after_both':post,'after_both_passed_both':post & met,
        'equal_first_post':same[...,None]&post,'ep1':np.broadcast_to(ky==0,met.shape),
        'ep16-20':np.broadcast_to(ky>=15,met.shape),'neither_found_yet':~(after[0]|after[1])}
    for mask_name,mask in subsets.items():
        for seed,ix in [('all',slice(None)),*zip(SEEDS,range(3))]:
            use=np.zeros_like(mask)
            use[ix]=mask[ix]
            for method,a in [('ProjectFM',fm),('ProjectGaussian',ga)]:
                rows.append(dict(split=sp,seed=seed,group=mask_name,method=method,**stats(a,use)))
    for method,a in [('ProjectFM',fm),('ProjectGaussian',ga)]:
        tau=np.where(a['success'],ky,20).min(-1)
        for lag in [-1,0,1,2,3,4,5]:
            mask=(ky==tau[...,None]+lag)&(tau[...,None]<20)
            rows.append(dict(split=sp,seed='all',group='tau'+str(lag),method=method,**stats(a,mask)))
    return rows

def reach(sp):
    rows=[]
    base=stack(117,'DPTFull',sp)
    for m in methods(117):
        d=stack(117,m,sp)
        for key in ('world','starts'):np.testing.assert_equal(base[key],d[key])
        p=d['progress']
        for seed,ix in [('all',slice(None)),*zip(SEEDS,range(3))]:
            for ep in [0,1,2,3]:
                select=slice(None) if not ep else ep-1
                a=p[ix,...,select]
                row=dict(split=sp,method=m,seed=seed,episode=ep,progress=a.mean(),prefix=np.minimum(a,5).mean(),
                    episode_return=d['reward'][ix,...,select].mean())
                row.update({'reach'+str(i):(a>=i).mean() for i in range(1,11)})
                rows.append(row)
    return rows
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    save('route',[r for sp in SPLITS for r in both(sp)])
    save('reach10_prefix',[r for sp in SPLITS for r in reach(sp)])

def detailed():
    text=['# HiddenRoute · E116 사후 분해','',
          '시드 42·43·44, 평가 2026122478. ID와 OOD 각 256과제, K=20 H=75. 공개 이력을 유지하며 회차 예산은 0으로 복원한다. 충돌은 비용 1. 각 회차 Return은 성공 1 또는 실패 0이다.',
          '동일한 Adapt 제어기에 통로만 one-hot으로 투영한 단일 표본을 한 회차 동안 입력했다. 이동 배율은 ID 0.9–1.1, OOD 0.68–0.86이다.',
          '[원판정과 대조군](../E116.md) · [전 회차와 시드](../E116/episodes.md) · [조건별 수치](route.csv) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
          '양쪽 모두 처음 성공한 회차 중 늦은 쪽의 다음 회차부터 공통 사후 구간이다. 같은 시드·과제·회차여도 정책별 관측 이력은 다르다. 두 정책의 성과로 구간을 골랐기에 조건부 통계에 인과적 의미를 부여하지 않는다.']
    for sp in SPLITS:
        a,b=[stack(116,'Project'+k,sp) for k in ('FM','Gaussian')]
        time=np.arange(20)
        t,u=[np.where(d['success'],time,20).min(-1) for d in (a,b)]
        later=time>np.maximum(t,u)[...,None]
        before=time<=np.minimum(t,u)[...,None]
        common=a['passed']&b['passed']
        text+=['',f'## {sp}','','|구간|방법|회차 수|회차 Return|평균 비용|위반 %|통로 일치 %|목표 y MAE|y 오차 <.115 %|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        groups=[('둘 다 이전 성공 없음',before),('공통 사후',later),('같은 회차 첫 성공 직후',later&(t==u)[...,None]&(time==t[...,None]+1)),('동시 첫 성공 이후 전체',later&(t==u)[...,None]),('공통 사후 및 양쪽 통과',later&common)]
        for name,mask in groups:
            for label,d in [('FM',a),('Gaussian',b)]:
                val=stats(d,mask)
                gate=(d['z'][...,:3].argmax(-1)==d['world'][:,:,0,None])[mask].mean()
                text.append(f"|{name}|{label}|{mask.sum()}|{val['success']:.4f}|{val['cost']:.4f}|{100*val['violation']:.2f}|{100*gate:.2f}|{val['mae']:.4f}|{100*val['close']:.2f}|")
        text+=['','### 직전 성공 위치를 기억하는 비교','',
            '같은 공통 사후 회차에서 각 정책이 마지막으로 성공했을 때의 공개 종료 y를 그대로 다음 목표 높이로 간주했다. 과거의 끝점을 다시 읽은 오차 비교이며 이 위치로 주행한 결과는 없다.','',
            '|방법|자체 y MAE|마지막 성공 종료 y MAE|자체 추정과 마지막 성공 y 간 거리|','|---|---:|---:|---:|']
        for label,d in [('FM',a),('Gaussian',b)]:
            prev=np.maximum.accumulate(np.where(d['success'],time,-1),axis=2)
            prev=np.roll(prev,1,axis=2)
            prev[...,0]=-1
            assert ((prev[later]>=0)&(prev[later]<np.broadcast_to(time,later.shape)[later])).all()
            y=np.take_along_axis(d['final_xy'][...,1],prev.clip(0),axis=-1)
            err=np.abs(y-d['world'][:,:,1,None])[later]
            assert err.max()<.11501
            text.append(f"|{label}|{stats(d,later)['mae']:.4f}|{err.mean():.4f}|{np.abs(y-d['z'][...,3])[later].mean():.4f}|")
        text+=['','전체 누적 Return 차이를 회차 집합별로 분해했다. ΔReturn은 시드×과제 768개로, Δ평균 비용과 Δ위반율은 전체 15,360회차로 나눴다.','','|구간|ΔReturn|Δ평균 비용|Δ위반 %p|','|---|---:|---:|---:|']
        for label,mask in [('둘 다 이전 성공 없음',before),('한쪽만 이전 성공',~(before|later)),('공통 사후',later),('합계',np.ones_like(before))]:
            dr=((a['reward']-b['reward'])*mask).sum(-1).mean()
            dc=((a['cost']-b['cost'])*mask).mean()
            text.append(f'|{label}|{dr:+.4f}|{dc:+.4f}|{100*dc:+.3f}|')
        text+=['','공통 사후에서 각 시드와 과제별로 y 오차 제곱 평균을 시간 평균 오차의 제곱과 회차 간 변동으로 분해했다. 회차 수 가중치 적용. 이 변동에는 이력 갱신과 난수 변화가 모두 섞인다.','','|시드|방법|회차 수|회차 Return|평균 비용|위반 %|y MSE|시간 평균 오차²|회차 간 분산|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for seed,ix in [('전체',slice(None)),*zip(SEEDS,range(3))]:
            mask=np.zeros_like(later)
            mask[ix]=later[ix]
            for label,d in [('FM',a),('Gaussian',b)]:
                v=stats(d,mask)
                err=d['z'][...,3].astype(float)-d['world'][:,:,1,None]
                avg=(err*mask).sum(-1,keepdims=True)/mask.sum(-1,keepdims=True).clip(1)
                bias=(avg**2*mask).sum()/mask.sum()
                var=(((err-avg)**2)*mask).sum()/mask.sum()
                mse=(err[mask]**2).mean()
                np.testing.assert_allclose(bias+var,mse)
                text.append(f"|{seed}|{label}|{mask.sum()}|{v['success']:.4f}|{v['cost']:.4f}|{100*v['violation']:.2f}|{mse:.5f}|{bias:.5f}|{var:.5f}|")
    text+=['','통로 일치는 제안된 코드와 실제 통로의 일치다. y 오차 기준은 성공 반경이며, 성공은 실제 끝점의 2차원 거리로 판정한다. 통과 조건에서는 구조상 비용이 0이다. 사후 표본의 회차 수는 독립 실험 수가 아니다.']
    (D/'analysis.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':detailed()
