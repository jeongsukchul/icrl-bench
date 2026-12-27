"""E145 report. Rates average each eligible prefix within controller, then controllers."""
from itertools import product
import numpy as np
from p0_spec import *

def probe_report(entry,save):
    i=145
    stats,jobs,paths,common={},[],[],{}
    sets=('Train',*SPLITS)
    ep=['|자료|방법|시드|회차|통로 n|통로 모순 %|목표 n|목표 모순 %|범위 밖 %|','|'+'---|'*9]
    seeds=['|자료|방법|시드|통로 n|통로 모순 %|목표 n|목표 모순 %|범위 밖 %|가림 수 일치 y n|해당 모순 %|','|'+'---|'*10]
    def rate(a,keep):
        return float(a[keep].mean()) if keep.any() else None
    def fmt(x):return '—' if x is None or not np.isfinite(x) else f'{x:.3f}'
    for s,m in product(SEEDS,METHODS[i]):
        h=next(h for h in HEADS if m.endswith(h))
        rows=[{'episode':t+1} for t in range(20)]
        for sp in sets:
            path=file(i,s,m,sp)
            paths.append(path)
            with np.load(path) as f:
                assert f['method']==m and f['split']==sp and f['seed']==s and f['eval_seed']==ES
                assert f['protocol']==digest(PLAN) and f['est_sha']==digest(modeldir(137,s)/('Fit'+h+'.msgpack'))
                for k in ('lane','episode','gate','y','matched','source_sha'):
                    np.testing.assert_array_equal(common.setdefault((sp,s,k),f[k]),f[k])
                g,y,t,ok=f['gate'],f['y'],f['episode'],f['matched']
                a=f['invalid'].astype(float)*100/int(f['count'])
                assert a.shape==(len(t),3) and (a>=0).all() and (a<=100).all() and (a[:,2]<=a[:,1]).all()
                assert (g|y).all() and (t>1).all() and (t<=20).all()
                assert int(f['count'])==(1 if h=='Point' else 256)
                if m.startswith('Match'):g,y=g&ok,y&ok
                vals=[rate(a[:,0],g),rate(a[:,1],y),rate(a[:,2],y),rate(a[:,1],y&ok),rate(a[:,0],g&ok)]
                stats[sp,m,s]=np.array(vals,dtype=float)
                seeds.append(f'|{sp}|{m}|{s}|{g.sum()}|{fmt(vals[0])}|{y.sum()}|{fmt(vals[1])}|{fmt(vals[2])}|{(y&ok).sum()}|{fmt(vals[3])}|')
                for k,row in enumerate(rows,1):
                    sel=t==k
                    ga,ya=g&sel,y&sel
                    row.update({sp+'/episode':k,sp+'/gate_count':int(ga.sum()),sp+'/goal_count':int(ya.sum())})
                    rates=[rate(a[:,0],ga),rate(a[:,1],ya),rate(a[:,2],ya)]
                    for key,z in zip(('gate_invalid_pct','goal_invalid_pct','out_of_range_pct'),rates):
                        if z is not None:row[sp+'/'+key]=z
                    ep.append(f'|{sp}|{m}|{s}|{k}|{ga.sum()}|{fmt(rates[0])}|{ya.sum()}|{fmt(rates[1])}|{fmt(rates[2])}|')
        jobs.append(entry(i,m,s,rows,paths[-3:]))
    def val(sp,m):return np.stack([stats[sp,m,s] for s in SEEDS])
    def signed(x):return f'{x:+.3f}' if np.isfinite(x) else '—'
    main=(val('OOD','FullFM')-val('OOD','EmptyFM'))[:,1]
    decision='이력 활용 신호' if main.mean()<=-5 and max(main)<0 else '개선 미관측' if main.mean()>=0 else '보류'
    lines=[f'주 비교 OOD FM 목표 y 모순율 Full−Empty {main.mean():+.3f}%p. 시드별 '+', '.join(f'{x:+.3f}' for x in main)+'%p. 평균 −5%p 이하이고 모두 음수이면 활용 신호, 평균 0 이상이면 개선 미관측이다.',
           '오프라인 진단. E130 Train 384지도와 E147 Original ID/OOD에서 시드당 각 256지도를 사용했다. 네 추정기가 동일한 이력을 읽는다. 예측 분포당 256표본, Point는 1개다.',
           '첫 성공 전 해당 축이 일부 배제된 미확정 회차만 집계했다. y 모순은 원 범위 이탈을 포함한다. 각 시드에서 회차를 합산한 뒤 시드 평균이다. 낮을수록 좋다.',
           'Full 전체, Empty 빈 접두, Drop 정보가 있는 실패 회차 제거. Match는 같은 수의 다른 실패 회차를 제거할 수 있는 부분집합만 표시한다. Drop과 Match의 직접 차이는 같은 부분집합에서만 계산한다. 전이 길이는 다를 수 있다.',
           'W&B에서 자료별 episode와 gate_invalid_pct, goal_invalid_pct, out_of_range_pct를 비교한다. 기회가 없는 회차는 결측 처리했다.','',
           '|자료|추정기|통로 Full−Empty %p|y Full−Empty %p|y Drop−Match %p|통로 Drop−Match %p|','|'+'---|'*6]
    for sp,h in product(sets,HEADS):
        diff=(val(sp,'Full'+h)-val(sp,'Empty'+h)).mean(0)
        mask=(val(sp,'Drop'+h)-val(sp,'Match'+h)).mean(0)
        lines.append(f'|{sp}|{h}|{diff[0]:+.3f}|{diff[1]:+.3f}|{signed(mask[3])}|{signed(mask[4])}|')
    lines+=['','|자료|방법|통로 모순 %|y 모순 %|범위 밖 %|','|'+'---|'*5]
    for sp,m in product(sets,METHODS[i]):
        v=val(sp,m).mean(0)
        lines.append(f'|{sp}|{m}|{fmt(v[0])}|{fmt(v[1])}|{fmt(v[2])}|')
    save(i,lines,decision,paths,jobs,ep,seeds)
