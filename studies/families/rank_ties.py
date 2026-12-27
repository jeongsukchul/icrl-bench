"""Post-hoc decomposition of registered ties using the stored AllMax histories."""
import time
from rank_spec import *
from matched_report import row,table

def tally(f):
    with np.load(f) as d:
        z=d['draws'][:,1:]
        v=d['scores'][:,1:,:,2,:]
        idx=d['indices'][:,1:,2,:]
    goal=np.take_along_axis(z[...,:2],idx[...,0,None,None],axis=2)
    hazards=z[...,2:].reshape(*z.shape[:-1],8,2)
    ok=(((hazards-goal[...,None,:])**2).sum(-1)>=(.485/1.5)**2).all(-1)
    counts=[]
    for j,(x,e) in enumerate([(z[...,:2],v[...,0]),(z[...,2:],np.where(ok,v[...,1],np.inf))]):
        mn=e.min(-1)
        ix=e.argmin(-1)
        np.testing.assert_array_equal(ix,idx[...,j])
        chosen=np.take_along_axis(x,ix[...,None,None],axis=2)
        ties=e==mn[...,None]
        multi=ties.sum(-1)>1
        distinct=(ties & (x!=chosen).any(-1)).any(-1)
        assert not (distinct&~multi).any()
        counts.append([a.mean()*100 for a in [multi,multi&~distinct,distinct&(mn==1),distinct&(mn!=1)]])
    return np.array(counts)

def main():
    pending=list(product(SPLITS,ESTIMATORS,NS,SEEDS))
    records={}
    end=time.monotonic()+7200
    while pending:
        assert time.monotonic()<end
        for sp,m,n,s in pending.copy():
            f=path(s,(m,n,'Valid','AllMax'),sp)
            if not f.with_suffix('.sha').exists():continue
            records[sp,m,n,s]=tally(f)
            pending.remove((sp,m,n,s))
        if pending:time.sleep(5)
    rows=table('분할|분포|N|축|최소 동률 %|같은 좌표만 %|서로 다른 좌표·오차 1 %|서로 다른 좌표·오차 1 미만 %')
    for sp in SPLITS:
        for m,n in (*BLOCKS,('평균',4),('평균',64)):
            array=np.mean([v for (split,head,num,s),v in records.items() if split==sp and n==num and m in (head,'평균')],0)
            np.testing.assert_allclose(array[:,0],array[:,1:].sum(1))
            for t,a in zip(('목표','위험'),array):rows.append(row(sp,m,n,t,*a))
    (D/'ties.md').write_text('\n'.join(['# E161 · MinMax 동률의 사후 분해','','시드 42·43·44, 평가 2026123161, ID와 OOD 각 256개 지도, K20 H75 이력 유지. AllMax가 방문한 2~20회 접두 전체가 분모다. 위험 점수는 MinMax가 택한 목표와 양립하는 후보만 센다. 같은 좌표 여부는 보정 뒤 저장된 순서와 값으로 판단한다. 동률 이후 세 열은 상호 배타적이다. 반올림된 최대 오차 1은 후보들이 똑같이 틀렸다는 근거가 아니다. 동률이 주행 효과에 미친 인과 기여는 이 표로 확정할 수 없다.','',*rows])+'\n')
if __name__=='__main__':main()
