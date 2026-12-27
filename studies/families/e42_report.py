"""Recompute paired comparisons from saved arrays, with fixed cross-fitted readers."""
from functools import lru_cache
import csv
import numpy as np
from e42 import OUT, BASE, METHODS, GRID, R, hashlib, read_nav
from shape_publish import ROOT, report, package


def groups(ids):
    l,shift,b,w,k=ids.T
    yield 'All',k>0
    for name,v in zip(('ID','Out06','Out12','In06','In12'),range(5)):
        yield name,(k>0)&(shift==v)
    yield 'Outer',(k>0)&np.isin(shift,[1,2])
    yield 'Inner',(k>0)&np.isin(shift,[3,4])
    for i,name in enumerate(('GMM16','FM+')):
        yield name,(k>0)&(b==i)
    for level in (2,4,8):
        yield f'M{level}',(k>0)&(l==level)
    for length in range(5):
        yield f'k{length*2}',k==length


def average(ids,v):
    # Prefix-weighted in each cell, equally weighted over behavior and level.
    return np.mean([v[(ids[:,0]==l)&(ids[:,2]==b)].mean(0)
                    for l in np.unique(ids[:,0]) for b in np.unique(ids[:,2])],0)


def boot(ids,v):
    rng=np.random.default_rng(4219)
    weights=rng.multinomial(1024,np.full(1024,1/1024),2000).astype(float)
    res=[]
    for l in (2,4,8):
        for b in range(2):
            ok=(ids[:,0]==l)&(ids[:,2]==b)
            w=ids[ok,3]
            a=np.stack([np.bincount(w,weights=y,minlength=1024) for y in v[ok].T],1)
            n=np.bincount(w,minlength=1024)
            res.append((weights@a)/(weights@n)[:,None])
    samples=np.mean(res,0)
    return np.quantile(np.c_[samples[:,0,None]-samples[:,1:3],samples[:,4]-samples[:,3]],[.025,.975],axis=0)


@lru_cache(None)
def analyze():
    with np.load(OUT) as f:
        assert tuple(f['methods'])==METHODS and np.array_equal(f['grid'],GRID)
        truth=f['truth']
        for path,sha in zip(f['inputs'],f['sha256']):
            assert hashlib.sha256((BASE/path).read_bytes()).hexdigest()==sha
        checks={k:f[k] for k in f.files if k.startswith(('alc_','dark_'))}
        tables=[]
        err=[]
        zeros=0
        for l in (2,4,8):
            ids,obs,inv,tru=read_nav(l)
            s,b,w,k=ids.T
            np.testing.assert_array_equal(truth,tru)
            np.testing.assert_array_equal(obs,f[f'obs{l}'])
            res=[np.c_[np.full(len(ids),l),ids]]
            for seed in (421,422):
                def get(key): return f[f'L{l}_{seed}_{key}']
                assert np.array_equal(ids,get('ids')) and np.array_equal(inv,get('inv'))
                assert np.all((w<512)!=(w[get('near')]<512))
                q,choices=get('q')[inv],get('choices')
                assert np.all(choices[...,0]!=choices[...,1])
                assert np.all(q>=0) and q.sum(-1).max()<=1+1e-12
                for method,dist in enumerate((q,get('gauss')[inv],get('proxy'))):
                    assert dist.min()>=-1.e-12 and dist.max()<=1+1e-6
                    picked=np.take_along_axis(dist,choices[:,:,method],-1)
                    np.testing.assert_allclose(picked,np.sort(dist,axis=-1)[...,-1:-3:-1])
                count=get('draw')
                for j,n in enumerate((1,16)):
                    values=(count[:,:,:n,None]==np.arange(25)).sum(-2)[inv]
                    np.testing.assert_array_equal(np.take_along_axis(values,choices[:,:,j+3],-1),
                                                  np.sort(values,axis=-1)[...,-1:-3:-1])
                centers=GRID[np.arange(2)[None,:,None,None],choices]
                hit=((centers-truth[s,w,None,None,None])**2).sum(-1)<R*R
                reward=hit@[1.,.5]
                np.testing.assert_array_equal(reward,get('reward'))
                expected=np.take_along_axis(q[:,:,None],choices,-1)@[1.,.5]
                np.testing.assert_allclose(expected,get('expected'))
                assert (expected[:,:,:1]+1e-12>=expected).all()
                err.append(float(get('gauss_error')))
                zeros+=int((get('mass')==0).sum())
                if seed==421:
                    res += [reward,hit[:,0,:,0],expected[:,0],get('distance'),get('regret')[:,0]]
                else:
                    res.append(reward[:,0])
            tables.append(res)
    ids,reward,immediate,expected,distance,regret,repeat=[np.concatenate(x) for x in zip(*tables)]
    records={}
    v=reward[:,0]
    for key,ok in groups(ids):
        records[key]=dict(count=int(ok.sum()),worlds=len(np.unique(ids[ok,3])),
                          **{name:average(ids[ok],a[ok]) for name,a in
                             [('hit2',v),('hit1',immediate),('expected',expected),
                              ('alt',reward[:,1]),('repeat',repeat)]})
    ok=ids[:,-1]>0
    ci=boot(ids[ok],v[ok])
    def diff(field='hit2',key='All'):
        a=records[key][field]
        return a[0]-a[1:3]
    rep=np.abs(diff('repeat')-diff())
    close=ok&(distance<=np.quantile(distance[ok],.1))
    pairs=(int(close.sum()),distance[close].max(),(regret[close]>1.e-10).mean(),regret[close].mean())
    structural=checks['dark_error'].max()<1e-10 and checks['dark_regret'].mean()<=.005
    good=structural and not zeros and max(rep)<=.003 and (ROOT/'reports/E43.md').exists()
    passing=good and np.all(diff()>=.02) and np.all(ci[0,:2]>0) and np.all(diff('alt')>0)
    passing=passing and all(np.all(diff(key=key)>0) for key in ('Outer','Inner','GMM16','FM+'))
    passing=passing and records['All']['hit2'][4]>records['All']['hit2'][3]
    verdict='C 설계 검토' if passing else ('현 과제 확대 기각' if good and np.any(ci[1,:2]<.02) else '미결 · 보류')
    return records,ci,checks,rep,pairs,max(err),zeros,verdict


def jobs42():
    rec,ci,checks,rep,pairs,err,zeros,verdict=analyze()
    for i,m in enumerate(METHODS):
        rows=[]
        for k in range(0,9,2):
            row=dict(prefix=k)
            for name in ('hit1','hit2','expected','alt','repeat'):
                row[name]=float(rec[f'k{k}'][name][i])
                for group in ('All','ID','Outer','Inner'):
                    row[f'{group}/{name}']=float(rec[group][name][i])
            rows.append(row)
        yield package('E42','Distribution shape','Gaussian',m,42,rows,
                      eval_seeds=list(range(101,109)),sobol=[421,422],bootstrap=4219,
                      task='NavSets',draw_seed=4200,history='pre-first-hit',worlds=1024)


def generate():
    rec,ci,c,rep,pairs,err,zeros,verdict=analyze()
    def row(k,v):
        return f'|{k}|'+''.join(f'{100*a:.3f}|' for a in v)
    v=rec['All']['hit2']
    lines=[f'# E42 · 분포 모양의 결정 가치 · {verdict}','','기존 2D 탐색에서 성공 전 이력을 고정한 두 번의 탐색 적중률(%). 적중 후에는 같은 행동을 반복한다. 첫 시도 전(k=0)은 주 지표에서 제외했다.',
           '', '|조건|'+'|'.join(METHODS)+'|','|---|'+ '---:|'*5]
    lines.extend(row(k,r['hit2']) for k,r in rec.items())
    lines += [row(k,rec['All'][k]) for k in ('hit1','expected','alt','repeat')]
    lines += ['',f"모든 조건에서 k≥2 이력 {rec['All']['count']:,}개. 평가 101–108 × 128세계, 세계별 ID·바깥 +.06/+.12·안쪽 −.06/−.12. 행동원은 학습 시드 42의 FM+ 및 GMM16 set이다. 방향 후보 2/4/8과 행동원 2개 조합을 균등 가중했다. 기존 K=40, H=1에서 첫 8회까지 이력 유지. 새 정책 학습·주행과 안전 비용은 없다.",
              '', 'hit1은 첫 선택 적중, expected는 수치 사후 기대 적중, alt는 보조 격자, repeat는 독립 적분이다. Draw는 같은 분포에서 뽑은 표본의 원판 빈도를 사용한다. 표본 좌표 평균을 사용하지 않는다.',
              '', '## 동일 세계 차이와 95% 구간 (%p)','']
    for i,(a,b) in enumerate(((0,1),(0,2),(4,3))):
        lines.append(f'- {METHODS[a]} − {METHODS[b]} {100*(v[a]-v[b]):+.3f} [{100*ci[0,i]:+.3f}, {100*ci[1,i]:+.3f}]')
    lines+=['',f'수치 적분 반복의 주 격차 변화 {100*rep[0]:.3f}, {100*rep[1]:.3f}%p. 빈 지지집합 {zeros}개. Gaussian 적분 48·96점 간 검사 표본 최대 절대 차이 {err:.3g}.',
            '', f'모멘트 최근접 거리 하위 10%({pairs[0]}건, 표준화 거리 ≤{pairs[1]:.5f}, 동률 포함)에서 이웃의 첫 행동을 쓸 때 기대 손실이 양수인 비율 {100*pairs[2]:.3f}%, 평균 손실 {100*pairs[3]:.4f}%p.',
            '', '## 구조 검산','',f"통제 DarkPoint 지도 ID·OOD 각 160장(2026121791–95), 15개 부분집합씩. 방향 확률 복원 최대 오차 {c['dark_error'].max():.3g}, 부호 KNN16 방향 후회 {100*c['dark_regret'].mean():.5f}%p. 목표 좌표만의 검사다.",
            '',f"Alchemy 48규칙, 2,425개 균등 믿음. 1차, 2차 포함, 즉시 보상까지 포함한 특징 랭크 {c['alc_ranks'].tolist()}.",
            '', '|입력|구별한 그룹|1회 기대 보상|2회 합산 기대 보상|','|---|---:|---:|---:|']
    counts=[2425]+[len(np.unique(g)) for g in c['alc_groups']]
    for label,n,vals in zip(('Full','1차','1+2차'),counts,c['alc_values']):
        lines.append(f'|{label}|{n}|{vals[:,0].mean():.6f}|{vals[:,1].mean():.6f}|')
    lines+=['',f"원 이력의 서로 다른 믿음 수 ID·순서 OOD 각각 {[len(np.unique(v)) for v in c['alc_seen']]}. 평가 2026121665, 32개 순서 × 48규칙, K=10, H=2, 회차 간 이력 유지. 위 표는 원 정책 Return과 별개인 균등 열거다. 다음 돌 축을 양측에 공개했다.",
            '', '## 해석 범위','', '2D의 25개 원판으로 한정된다. KNN은 모멘트만으로 참 원판 질량을 회귀한 비교군이다. 훈련 절반의 수치 적분 정답이 필요하다. 2,000회 세계 부트스트랩은 고정한 판독기와 행동원에 조건부이며 판독기 재학습과 학습 시드 변동은 포함하지 않는다. Full은 혼합 사전의 최적 선택이다. 이동별 최적이나 실제 목표를 아는 선택은 아니다. 공개 이력만 읽는 모델, 학습한 FM의 우열은 판정하지 않는다.',
            '', 'W&B 가로축 prefix, 세로축 hit2, hit1, expected. All, ID, Outer, Inner의 같은 이름 지표는 집계 상수다. [모든 분해표](E42/breakdown.csv) · [검산 배열](../raw/E42-42.npz)']
    with (ROOT/'reports/E42/breakdown.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['group','n','worlds','method','hit1','hit2','expected','alt','repeat'])
        for name,r in rec.items():
            for i,m in enumerate(METHODS):
                w.writerow([name,r['count'],r['worlds'],m]+[r[k][i] for k in ('hit1','hit2','expected','alt','repeat')])
    report('E42',lines,verdict,[OUT],jobs42)


if __name__=='__main__':
    generate()
