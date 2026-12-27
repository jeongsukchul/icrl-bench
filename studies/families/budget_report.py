"""Report every candidate budget with paired contrasts and per-episode endpoints."""
import json
from itertools import combinations
import numpy as np
from budget_spec import (ID, EVAL, SEEDS, COUNTS, CELLS, SMALL, DIRECT, SOURCES, SPLITS,
                         ROOT, guard, out, read, digest, name)
from shape_publish import report
from matched_report import table, row

D = out(ID)
INTRO = [f'평가 {EVAL}, 학습 시드 42~50. ID·OOD 각 256개 공통 지도, K20 H75. 회차 간 이력을 유지하고 매회 예산 0을 복원했다. 보상과 비용 모두 이진이다. 위반율은 완료 회차 기준이다.',
         'E156과 동일한 개발 지도 및 가중치를 사용한 탐색 비교다. N32와 후보 수에 무관한 DPTFull·ASTEROIDFull은 검산한 E156 원본을 재사용한다. 나머지 N은 각자 닫힌 고리로 주행한다.',
         '각 축에서 최대 오차가 0.5 이하인 첫 후보를 사용한다. 전부 탈락하면 최소 오차 후보를 쓴다. N1은 채점으로 선택을 바꿀 수 없다. 공통 난수의 앞 N개를 쓰며 이력이 갈린 뒤에는 학습된 분포의 후보도 달라질 수 있다.',
         '주 비교는 N2·4·8의 동일 지도·시드 내 평균에서 같은 예산 TrainPrior를 뺀 OOD 누적 Return이다. 4개 대조별 양측 98.75% 구간, 지도와 학습 시드를 교차 재표집한 8000회 bootstrap을 썼다. 그 밖의 차이는 기술 통계다.']
COLS='분할|방법|N|누적 Return|누적 Cost|평균 Cost|회차 위반 %'


def inputs():
    entries=[]; paths=[]; values=[]
    for s in SEEDS:
        folder=D/f's{s}'
        values.append(read(folder/'metrics.npz'))
        entries.extend(json.loads((folder/'entries.json').read_text()))
        for key,sha in json.loads((folder/'hashes.json').read_text()).items():
            path=ROOT/'raw'/key
            assert digest(path)==sha
            paths.append(path)
    assert len(paths)==len(set(paths))==666 and len(entries)==333
    for sp in SPLITS:
        for f in values:
            for key in ('world','starts'):
                np.testing.assert_array_equal(f[sp+key],values[0][sp+key])
    (D/'entries.json').write_text(json.dumps(entries,allow_nan=False))
    return values,entries,paths


def paired_bootstrap(raw):
    # Same random seed and map multiplicities for all budgets and sources.
    rng=np.random.default_rng(2026125157)
    sw=rng.multinomial(9,[1/9]*9,8000)/9.
    mw=rng.multinomial(256,[1/256]*256,8000)/256.
    weights=(sw[:,:,None]*mw[:,None,:]).reshape(8000,-1)
    x=np.stack(list(raw.values()),axis=2)
    boots=(weights@x.reshape(9*256,-1)).reshape(8000,len(raw),4)
    return {k:(x[:,:,i].mean(1),boots[:,i]) for i,k in enumerate(raw)}


def build():
    guard()
    data,entries,paths=inputs()
    prefix='k|회차 Return|회차 Cost|회차 위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %'
    curves=table('분할|방법|N|'+prefix)
    episodes=table('분할|방법|N|시드|'+prefix)
    absolute=table(COLS); seeds=table('시드|'+COLS); small=table(COLS)
    diag=table('분할|방법|N|5회 내 발견 %|20회 내 발견 %|발견 후 성공 %|전부 탈락 한 축 이상 %|통로 탈락 %|목표 탈락 %|후보에 없는 조합 %|통로 수|y 폭')
    metrics={}; raw={}
    for sp in SPLITS:
        for m,n in CELLS:
            key=sp+name(m,n)
            a=np.stack([u[key] for u in data])
            v=np.stack([u[key+'diag'] for u in data])
            assert np.isfinite(a).all() and np.isfinite(v).all()
            raw[key]=a[:,:,-1,3:]
            absolute.append(row(sp,m,n or '—',*raw[key].mean((0,1))))
            for si,s in enumerate(SEEDS):
                seeds.append(row(s,sp,m,n or '—',*raw[key][si].mean(0)))
                for k,b in enumerate(a[si].mean(0),1):
                    episodes.append(row(sp,m,n or '—',s,k,*b))
            avg=a.mean((0,1))
            for k,b in enumerate(avg,1):curves.append(row(sp,m,n or '—',k,*b))
            other=v.mean((0,1,2))
            info=[*(other[[3,4,5,7]]*100),*other[10:12]] if n else ['—']*6
            post=v[...,2].sum()/v[...,1].sum() if v[...,1].sum() else None
            diag.append(row(sp,m,n or '—',100*v[:,:,4,0].mean(),100*v[:,:,-1,0].mean(),
                            100*post if post is not None else '—',*info))
            metrics[key]=dict(episodes=avg.tolist(), by_seed=raw[key].mean(1).tolist(),
                              fallback=float(other[3])*100,hit=float(v[:,:,-1,0].mean())*100)
        for m in SOURCES:
            raw[sp+m+'Small']=np.mean([raw[sp+name(m,n)] for n in SMALL],axis=0)
            small.append(row(sp,m,'2·4·8',*raw[sp+m+'Small'].mean((0,1))))
    (D/'scores.json').write_text(json.dumps(metrics,allow_nan=False))
    samples=paired_bootstrap(raw)
    results={}
    deltas=table('분할|대조|Δ누적 Return|구간|Δ누적 Cost|Δ평균 Cost|구간|Δ위반 %p|양수 시드|시드 순 ΔReturn')
    def compare(sp,label,pairs):
        signs,boots=[sum(w*samples[sp+key][j] for key,w in pairs) for j in (0,1)]
        lo,hi=np.quantile(boots,[.00625,.99375],axis=0)
        avg=signs.mean(0)
        results[sp,label]=avg,lo,hi,signs
        deltas.append(row(sp,label,avg[0],f'[{lo[0]:+.5f}, {hi[0]:+.5f}]',avg[1],avg[2],
                          f'[{lo[2]:+.5f}, {hi[2]:+.5f}]',avg[3],int((signs[:,0]>0).sum()),
                          ', '.join(f'{x:+.5f}' for x in signs[:,0])))
    for sp in SPLITS:
        for m in SOURCES:
            if m!='TrainPrior':
                pair=[(m+'Small',1),('TrainPriorSmall',-1)]
                compare(sp,m+' small − TrainPrior small',pair)
                compare(sp,m+' relative small − large',pair+[(name(a,n),w) for n in (32,64) for a,w in [(m,-.5),('TrainPrior',.5)]])
        for n in COUNTS:
            for a,b in combinations(SOURCES,2):
                if a=='TrainPrior':a,b=b,a
                compare(sp,name(a,n)+' − '+name(b,n),[(name(a,n),1),(name(b,n),-1)])
            for m in SOURCES:
                ref=list(DIRECT)
                if n!=32:ref.append(name(m,32))
                if n>1 and n!=64:ref.append(name(m,n//2))
                for b in ref:
                    compare(sp,name(m,n)+' − '+b,[(name(m,n),1),(b,-1)])
    verdicts=[]; texts=[]
    for m in SOURCES:
        if m=='TrainPrior':continue
        label=m+' small − TrainPrior small'
        avg,lo,hi,signs=results['OOD',label]
        risk=[results[sp,label] for sp in SPLITS]
        safe=all(z[2][2]<=.01+1e-10 and z[2][3]<=1+1e-10 for z in risk)
        unsafe=any(z[0][3]>1+1e-10 for z in risk)
        ok=avg[0]>=.5 and lo[0]>0 and (signs[:,0]>0).all() and safe
        verdict='재현 후보' if ok else '확대 중단' if hi[0]<=0 or unsafe else '보류'
        verdicts.append(m+' '+verdict)
        texts.append(f'{label} OOD ΔReturn {avg[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}], Δ평균 Cost {avg[2]:+.4f}, Δ위반 {avg[3]:+.3f}%p. 양수 {(signs[:,0]>0).sum()}/9. {verdict}.')
    desc='발견 후 성공률은 최초 성공 이후 회차를 합산해 계산했다. 탈락은 해당 축에서 모든 후보가 기준을 초과한 회차 비율이다. N1도 이때 원래 유일한 후보를 사용한다. relative small − large는 TrainPrior 대비 차이가 작은 예산과 N32·64 평균 사이에서 얼마나 변했는지를 나타낸다.'
    for key,t in [('episodes',episodes),('curves',curves),('seeds',seeds),('diagnostics',diag),('deltas',deltas),('summary',absolute)]:
        (D/(key+'.md')).write_text('\n'.join(['# E157 · HiddenRoute AllMax N','',*INTRO,desc,'',*t])+'\n')
    lines=['# E157 · HiddenRoute AllMax 후보 수','',' · '.join(verdicts),'',*texts,'',*INTRO,
        '[회차 평균](E157/curves.md) · [전 회차](E157/episodes.md) · [시드](E157/seeds.md) · [진단](E157/diagnostics.md) · [짝지은 비교](E157/deltas.md)',
        '','## 작은 예산 평균','',*small,'','## 전체 결과','',*absolute,'',desc,'',*diag,'',*deltas]
    report('E157',lines,' · '.join(verdicts),paths,lambda:entries)


if __name__=='__main__':build()
