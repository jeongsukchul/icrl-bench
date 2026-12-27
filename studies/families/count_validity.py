"""Held-out event transport and geometric checks, excluded from action selection."""
import json
import numpy as np
from count_spec import ID, SEEDS, SOURCES, COUNTS, SPLITS, read, file, modeldir, out
from matched_report import table,row

def violations(c):
    coords=c.reshape(*c.shape[:-1],9,2)*1.5
    radii=np.array([.305]+[.18]*8)
    diff=coords[...,0,None,:]-coords[...,1:,:]
    cross=(np.linalg.norm(diff,axis=-1)<.485-1e-6).any(-1)
    broken=cross|((np.abs(coords)>1.5-radii[:,None]+1.e-6).any((-1,-2)))
    broken|=(np.linalg.norm(coords,axis=-1)<radii+.10-1.e-6).any(-1)
    for i in range(1,8):
        dist=np.linalg.norm(coords[...,i,None,:]-coords[...,i+1:,:],axis=-1)
        broken|=(dist<.36-1.e-6).any(-1)
    return broken,cross

def report():
    assert ID==159
    scores=table('시드|묶음|검증 BCE|교환 BCE|정답 1회 %|5회 %|20회 %|교환 1회 %|5회 %|20회 %')
    rates=[]
    for s in SEEDS:
        a=json.loads((modeldir(ID,s)/'validation.json').read_text())
        assert a['held']==48
        p=np.array([a['passes'][k] for k in ('true','swap')])*100
        rates.append(p)
        for i,k in enumerate(('목표','위험')):
            scores.append(row(s,k,a['validation'][i],a['shuffled'][i],*p[:,:,i].ravel()))
    avg=np.mean(rates,axis=0)
    for i,k in enumerate(('목표','위험')):
        scores.append(row('평균',k,'—','—',*avg[:,:,i].ravel()))
    geo=table('분할|방법|N|새 조합 %|선택 지도 제약 위반 %|목표와 위험 간격 미달 %|조합으로 새로 발생 %')
    for sp in SPLITS:
        for m in SOURCES:
            for n in COUNTS:
                cells=[]
                for s in SEEDS:
                    d=read(file(s,m,n,sp))
                    z,a,e=d['selected'],d['draws'],d['errors']
                    broken,cross=violations(z)
                    new=~(a==z[:,:,None]).all(-1).any(-1)
                    ids=np.maximum(e,.5).argmin(2)
                    src=np.take_along_axis(a,ids[...,None],axis=2)
                    fresh=cross & ~violations(src)[1].any(2)
                    assert not (fresh&~new).any()
                    if m in SOURCES[:2]:assert not violations(src)[0].any()
                    cells.append([v.mean()*100 for v in [new,broken,cross,fresh]])
                geo.append(row(sp,m,n,*np.mean(cells,axis=0)))
    lines=['# E159 · 검증 지도와 후보 재조합','',
        '시드당 학습과 분리한 48개 지도의 완료 이력으로 측정했다. 정답 통과율은 해당 이력 전체에서 최대 오차가 0.5 이하인 비율이다. 실제 주행의 정답 보유율을 뜻하지 않는다.','',*scores,'',
        '아래는 사후 계산이다. 회차마다 최종 제어기에 들어간 조합을 기준으로 계산했다. 지도 배치 제약은 초기점과 거리, 좌표 범위, 물체끼리 간격이다. 주행 예산 위반율과 별개다. 마지막 열은 두 원본에서 모두 목표와 위험 간격이 유효했으나 재조합 뒤 간격이 미달한 비율이다. 분모는 모든 회차다.','',*geo]
    (out(ID)/'validity.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':report()
