"""Preregistered paired replay checks and per-episode reports for E35."""
import hashlib
import numpy as np
from results import ROOT, REPO, LINK, SPLITS, load, path, outdir, csvout, jobs, boot, write, rid

E = 'E35'
SEEDS = (42, 43, 44)
N, K, H = 256, 20, 75
METHODS = ['Original','Adaptive','ExploreOnly','Reduced','MeanCode','PreHalf','Quarter','Yoked','SCARED']
SCALES = [(1,1),(1,.25),(1,0),(.5,.5),(0,0),(.5,1),(.25,.25),(1,.25)]
LABELS = ['Return', 'Cost', '위반율(%p)', '발견율(%p)']


def check_raw():
    protocol = REPO/'research/protocols/20261218_student_exploration.md'
    assert protocol.read_bytes() == (ROOT/'checks/E35-original.md').read_bytes()
    digest = hashlib.sha256((REPO/'studies/families/e35.py').read_bytes()).hexdigest()
    for seed in SEEDS:
        meta = None
        for sp in SPLITS:
            with np.load(path(E,seed,sp)) as z:
                assert list(z['methods']) == METHODS and z['source'] == digest
                assert z['K'] == K and z['H'] == H and z['budget'].shape == (N,)
                assert np.isfinite(z['budget']).all() and (z['budget']>0).all()
                assert np.isfinite(z['layout']).all() and np.unique(z['layout'][:,0],axis=0).shape[0] == N
                np.testing.assert_array_equal(z['scales'], SCALES)
                hashes = tuple(str(z[k]) for k in ('sha','reference','adapter','teacher','evaluator'))
                assert all(len(h) == 64 for h in hashes) and meta in (None, hashes)
                meta = hashes
                r, c, l = (z[k] for k in ('reward','cost','length'))
                assert np.isin(r,[0,1]).all() and (l[r==0]==H).all()
                donor = z['donor']
                assert (np.sort(donor)==np.arange(N)).all() and (donor!=np.arange(N)).all()
                cut = np.where(r[0].any(1), r[0].argmax(1)+1, K)
                np.testing.assert_array_equal(z['switch'], cut[donor])
                for i,j in ((0,1),(0,2),(3,5),(0,7)):
                    prefix = np.arange(K) < z['switch'][:,None] if j==7 else r[i].cumsum(1)-r[i]==0
                    for item in (r,c,l):
                        np.testing.assert_array_equal(item[i][prefix],item[j][prefix])


def aggregate(a):
    r = a['return']
    return np.stack([r.sum(1),a['cost'].mean(1),a['violation'].mean(1),100.*r.any(1)],-1)


def decide(d, comparison, bounds):
    # Positive is better for R and discovery, negative for cost and violations.
    out = d['OOD'][:, :3]
    r,c,v = out.mean(0)
    ri,ci,vi = d['ID'].mean(0)[:3]
    signs = (out[:,1:]<=0).all() and (out[[0,2],1:].mean(0)<0).all()
    passed = (r>=-.5 and c<=-.5 and v<=-.5 and signs and ri>=-.5 and ci<=.5 and vi<=.5)
    if passed:
        y = comparison['Yoked']
        timing = y[0]>=-.5 and y[1]<0 and y[2]<0
        dominates = any(np.all(comparison[m] * [1,-1,-1,1] <= 0) for m in ('Quarter','Reduced'))
        if timing and not dominates:
            return '선별 통과 · P1 조건부 폭 조절 학습 후보'
        return '선별 통과 · 고정 폭 및 시간 감쇠 대조 우선'
    if bounds[1,0]>-.5 or bounds[2,0]>-.5 or bounds[0,1]<-.5:
        return '등록 효과 크기 기각 · 같은 전환 폭 튜닝 중단'
    return '보류 · 등록 기준 미통과, 같은 전환 폭 튜닝 중단'


def phase_rows(data):
    for sp in SPLITS:
        for m in METHODS:
            for s in (*SEEDS,'all'):
                subset = SEEDS if s=='all' else [s]
                a = {k:np.vstack([data[sp,i][m][k] for i in subset]) for k in data[sp,42][m]}
                r,c,v,l = (a[k] for k in ('return','cost','violation','length'))
                pre = r.cumsum(1)-r==0
                for name,mask in [('search',pre),('repeat',~pre)]:
                    total_steps = l[mask].sum()
                    def mean(x):return x[mask].mean() if mask.any() else None
                    yield dict(split=sp,method=m,seed=s,phase=name,exposure=mask.sum()/len(r),
                               failures=(1-r[mask]).sum()/len(r),mean_return=mean(r),mean_cost=mean(c),
                               violation_pct=mean(v),cost_per_step=c[mask].sum()/total_steps if total_steps else None,
                               cost_contribution=c[mask].sum()/r.size,violation_contribution=v[mask].sum()/r.size)


def reports():
    check_raw()
    data, hashes, _, logs = load(E)
    out = outdir(E)
    csvout(out/'episodes.csv', logs)
    phases = list(phase_rows(data))
    csvout(out/'phases.csv',phases)
    values = {(sp,m):np.stack([aggregate(data[sp,s][m]) for s in SEEDS]) for sp in SPLITS for m in METHODS}
    effects, intervals, byseed, summary = [], {}, [], []
    for sp in SPLITS:
        for m in METHODS:
            a = values[sp,m]
            for s,x in zip(SEEDS,a.mean(1)):
                byseed.append(dict(split=sp,method=m,seed=s,R=x[0],C=x[1],V_pct=x[2],found_pct=x[3]))
            x = a.mean((0,1))
            summary.append(dict(split=sp,method=m,R=x[0],C=x[1],V_pct=x[2],found_pct=x[3]))
            sub = [i for i in phases if i['split']==sp and i['method']==m and i['seed']=='all']
            np.testing.assert_allclose([sum(i[k] for i in sub) for k in ('exposure','failures','cost_contribution','violation_contribution')],
                                       [K,K-x[0],x[1],x[2]])
            for base in ['Original','Adaptive','SCARED']:
                if base==m:continue
                delta = a-values[sp,base]
                ci = boot(delta,E)
                intervals[sp,m,base] = ci
                for i,metric in enumerate(LABELS):
                    y = delta[:,:,i]
                    effects.append(dict(split=sp,method=m,baseline=base,metric=metric,mean=y.mean(),
                                        low=ci[i,0],high=ci[i,1],s42=y[0].mean(),s43=y[1].mean(),
                                        s44=y[2].mean(),without43=y[[0,2]].mean()))
    csvout(out/'contrasts.csv',effects)
    csvout(out/'seeds.csv',byseed)
    csvout(out/'summary.csv',summary)
    d = {sp:(values[sp,'Adaptive']-values[sp,'Original']).mean(1) for sp in SPLITS}
    comp = {m:(values['OOD','Adaptive']-values['OOD',m]).mean((0,1)) for m in METHODS}
    verdict = decide(d,comp,intervals['OOD','Adaptive','Original'])
    lines = ['# E35 · 첫 성공 전후 Gaussian Student 탐색 폭', '', '**사전 판정** '+verdict,'',
             '[등록 원본](../checks/E35-original.md) · [1–20회차 전체](E35/episodes.md) · [시드별 곡선](E35/episodes.csv) · [시드별 요약](E35/seeds.csv) · [짝지은 차이](E35/contrasts.csv) · [구간 분해](E35/phases.csv)','',
             'E04의 동결 정책 42·43·44. 학습 전이 30M씩, 신규 학습 0. 평가 2026122435, ID와 OOD 각각 같은 256개 과제를 세 시드가 공유한다. K=20, H=75, 이력 유지, 매회 예산 복원. 누적 Return은 성공 회차 수, Cost는 회차 평균, 위반율은 해당 예산을 초과한 회차 비율이다. 발견율은 한 번 이상 성공한 과제 비율이다.','',
             '첫 성공 다음 회차부터 8스텝 단위 코드 갱신에 새 폭을 적용한다. 정책 행동 잡음은 유지한다. MeanCode는 클립 전 Gaussian 평균이다. Yoked는 다른 과제의 첫 성공 시점에 전환한다. SCARED는 훈련 정보와 업데이트량이 다른 참조군이다.','',
             '세 시드 모두 ID Original을 기존 평가기로 재현했다. 초기 폭이 같은 조건에서 첫 성공까지 행동과 회차 결과가 일치했다. Adaptive의 발견율 보존은 구현 검산 조건이다.']
    episodes = ['# E35 · 전 회차 평균과 누적 결과', '', '평가 2026122435 · 학습 42–44 · 분포당 256과제 공유 · K=20 H=75 · 이력 유지 · 매회 예산 독립. 위반율과 발견율 단위는 %.']
    for sp in SPLITS:
        lines += ['', '## '+sp,'','|방법|전→후|누적 Return|평균 Cost|회차 위반율|발견율|','|---|---|---:|---:|---:|---:|']
        for m,pair in zip(METHODS,SCALES+[None]):
            width = '—' if pair is None else f'{pair[0]}→{pair[1]}'
            r,c,v,f = values[sp,m].mean((0,1))
            lines.append(f'|{m}|{width}|{r:.3f}|{c:.3f}|{v:.3f}%|{f:.2f}%|')
            block = [a for a in logs if a['split']==sp and a['method']==m]
            episodes += ['', f'## {sp} · {m}','','|k|Return|Cost|위반율|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율|발견율|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for k in range(1,K+1):
                fields = ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered_pct')
                x = [np.mean([a[key] for a in block if a['episode']==k]) for key in fields]
                episodes.append(f'|{k}|'+''.join(f'{v:.4f}|' for v in x))
        lines += ['','### Adaptive − Original','','|지표|평균 [95% 구간]|42|43|44|43 제외|','|---|---:|---:|---:|---:|---:|']
        for row in effects:
            if (row['split'],row['method'],row['baseline'])==(sp,'Adaptive','Original'):
                lines.append('|{metric}|{mean:+.3f} [{low:+.3f}, {high:+.3f}]|{s42:+.3f}|{s43:+.3f}|{s44:+.3f}|{without43:+.3f}|'.format(**row))
        lines += ['','|방법·구간|노출 회차|실패 횟수|평균 Return|평균 Cost|위반율|','|---|---:|---:|---:|---:|---:|']
        for row in phases:
            if row['split']==sp and row['seed']=='all' and row['method'] in ('Original','Adaptive','SCARED') and row['exposure']:
                lines.append('|{method} · {phase}|{exposure:.3f}|{failures:.3f}|{mean_return:.3f}|{mean_cost:.3f}|{violation_pct:.3f}%|'.format(**row))
    lines += ['','search는 첫 성공 회차까지, repeat는 그 뒤다. 구간별 과제 구성과 노출은 방법마다 달라질 수 있다. 구간은 시드와 공유 과제를 각각 재표집한 쌍체 bootstrap 2,000회다. 기존 3개 정책의 재사용으로 일반화에 제한이 있다.',
              '', 'OOD 평균 Cost −0.50, 회차 위반율 −0.50%p 이상 감소와 Return 손실 0.50 이하를 요구한다. 시드별 방향과 ID 한계, 대조 조건은 등록 원본에 따른다. 성공 시점에 따른 폭 조절만 평가하므로 FM의 이점과 과제별 posterior의 가치를 분리할 수 없다.',
              '','## 로컬 W&B','',f'[icrl-bench]({LINK}) · experiment_id=E35 · comparison_suite=family-1218-E35 · job_type=eval · tag=family-1218. config.method로 묶고 ID, OOD의 episode 축에서 cumulative_return, mean_cost, cumulative_violation, discovered_pct를 비교한다.','']
    for m in METHODS:
        lines.append('- '+m+'  '+' · '.join(f'[s{s}]({LINK}/runs/{rid(E,m,s)})' for s in SEEDS))
    (out/'episodes.md').write_text('\n'.join(episodes)+'\n')
    (out/'draft.md').write_text('\n'.join(lines)+'\n')
    runs = list(jobs(E,logs))
    assert len(runs)==27 and len(logs)==1080 and all(len(rows)==K for _,rows in runs)
    write(out/'check.json',sha256=hashes,verdict=verdict,runs=len(runs))
    print(verdict)


if __name__ == '__main__':
    reports()
