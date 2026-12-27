"""Check how often the two score heads selected different source maps."""
from valid_spec import *
from matched_report import row,table


def blocks():
    rows=table('분할|실제 주행|목표와 위험의 출처 상이 %|호환성으로 위험 선택 변경 %|위험 후보가 하나뿐 %|목표 이동 %|위험 좌표 이동 %')
    for sp in SPLITS:
        for cell in CELLS:
            m,n,kind,rule=cell
            idx=RULES.index(rule)
            buf=[]
            for s in SEEDS:
                with np.load(path(s,cell,sp)) as d:
                    g,h=np.moveaxis(d['indices'][:,:,idx],-1,0)
                    risk=d['scores'][...,idx,1]
                    best=np.maximum(risk,.5).argmin(-1) if not idx else risk.argmin(-1)
                    z=d['draws']
                    raw=d['unconstrained'] if kind=='Valid' else z
                    changed=(raw!=z).reshape(256,20,n,9,2).any(-1)
                    assert not ((g[:,0]!=0)|(h[:,0]!=0)).any()
                    selected=d['selected']
                    hazard=z[...,2:].reshape(256,20,n,8,2)
                    sep=selected[:,:,None,None,:2]-hazard
                    ok=((sep**2).sum(-1)>=(.485/1.5)**2).all(-1)
                    if kind=='Valid':
                        assert np.take_along_axis(ok,h[...,None],axis=2).all()
                        assert np.array_equal(np.take_along_axis(ok,best[...,None],axis=2)[...,0],best==h)
                    else:assert (best==h).all()
                    buf.append([(g!=h).mean(),(best!=h).mean(),(ok.sum(-1)==1).mean(),
                                changed[...,0].mean(),changed[...,1:].mean()])
            r=np.mean(buf,axis=0)*100
            rows.append(row(sp,label(*cell),r[0],r[1],r[2] if kind=='Valid' else '—',*r[3:]))
    return ['각 주행의 20회 평균이다. 호환성으로 인한 변경은 같은 보정 후보에서 선택한 목표와 겹치는 위험 묶음을 제외하자 위험 선택이 달라진 경우다. 목표와 위험 이동률은 전체 제안 좌표 기준이다.','',*rows]
