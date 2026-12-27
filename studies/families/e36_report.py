"""Package episode records, verify replay independently, and apply the E36 rule."""
import hashlib
import numpy as np
from results import ROOT, REPO, LINK, SPLITS, load, path, outdir, csvout, jobs, boot, write, rid
from e35_report import aggregate

E = 'E36'
SEEDS = (42, 43, 44)
POLICIES = ('Student','SCARED')
MODES = ('Fixed','Yaw')
N, K, H = 256, 20, 75
METHODS = [f'{p}_{q}_{m}' for p in POLICIES for q in MODES for m in ('Base','Replay')]
LABELS = ('누적 Return','평균 Cost','회차 위반율(%p)','발견율(%p)')


def inspect_pair(z, reset):
    r,c,l = [z[q] for q in ('reward','cost','length')]
    assert r.shape==c.shape==l.shape==(2,N,K) and np.isin(r,[0,1]).all()
    assert (l[r==0]==H).all() and (l>=1).all() and (l<=H).all()
    act,steps,reuse,pose = [z[q] for q in ('action','step_cost','replay','pose')]
    assert np.isfinite(act).all() and (np.abs(act)<=1).all() and np.isfinite(pose).all()
    assert np.isfinite(steps).all() and (steps>=0).all() and (steps<=5).all()
    np.testing.assert_array_equal(steps.sum(-1),c)
    assert not reuse[0].any() and not reuse[1,:,0].any()
    yaw = z['yaw']
    for i in range(2):
        np.testing.assert_allclose(pose[i,:,:,0,2],yaw,rtol=0,atol=1e-5)
        np.testing.assert_allclose(pose[i,:,:,0,:2],0,rtol=0,atol=1e-5)
    np.testing.assert_allclose(yaw-yaw[:,:1],z['offsets'],atol=1e-6)
    clean = (r==1)&(c==0)
    past = (np.cumsum(clean[0],axis=-1)-clean[0])>0
    used = reuse.any(-1)
    np.testing.assert_array_equal(used[1,:,1:],clean[1,:,:-1])
    replay = reuse[1,:,1:]
    expected = clean[1,:,:-1,None] & (np.arange(H)<np.minimum(l[1,:,:-1],l[1,:,1:])[...,None])
    np.testing.assert_array_equal(replay,expected)
    np.testing.assert_array_equal(act[1,:,1:][replay],act[1,:,:-1][replay])
    for a in (act,steps,pose,r,c,l):
        np.testing.assert_array_equal(a[0][~past],a[1][~past])
    if reset=='Fixed':
        np.testing.assert_array_equal(used[1],past)
        assert clean[1][past].all()
        np.testing.assert_array_equal(l[1,:,1:][used[1,:,1:]],l[1,:,:-1][used[1,:,1:]])
    delta = np.abs(np.diff(yaw,axis=1,prepend=yaw[:,:1]))*180/np.pi
    handoff = used & (reuse.sum(-1)<l)
    replay_cost = (steps*reuse).sum(-1)
    return dict(reward=r,cost=c,length=l,used=used,handoff=handoff,delta=delta,
                tape_cost=replay_cost,tail_cost=np.where(handoff,c-replay_cost,0))


def package():
    protocol = REPO/'research/protocols/20261218_success_replay.md'
    assert protocol.read_bytes()==(ROOT/'checks/E36-original.md').read_bytes()
    source = hashlib.sha256((REPO/'studies/families/e36.py').read_bytes()).hexdigest()
    raw = {}
    for stream,sp in enumerate(SPLITS,101):
        reference = {}
        for s in SEEDS:
            parts=[]
            for pol in POLICIES:
                for reset in MODES:
                    f=ROOT/'raw'/E/f'{pol}-{s}-{sp}-{reset}.npz'
                    raw[str(f.relative_to(ROOT/'raw'))]=hashlib.sha256(f.read_bytes()).hexdigest()
                    with np.load(f) as z, np.load(path('E35',s,'ID')) as old:
                        assert (z['seed'],z['split'],z['policy'],z['condition'])==(s,sp,pol,reset)
                        assert z['eval_seed']==2026122436 and z['source']==source
                        assert z['sha']==old['sha' if pol=='Student' else 'reference']
                        if sp=='ID' and reset=='Fixed':assert z['reference_id_verified']
                        if pol=='Student': assert z['adapter']==old['adapter'] and z['teacher']==old['teacher']
                        offsets=np.zeros((N,K),np.float32)
                        if reset=='Yaw':
                            offsets[:,1:]=np.deg2rad(np.random.default_rng([2026122436,stream,36]).uniform(-10,10,(N,K-1)))
                        np.testing.assert_array_equal(z['offsets'],offsets)
                        for name in ('layout','budget','keys','yaw'):
                            a=z[name]; tag=name+reset if name=='yaw' else name
                            np.testing.assert_array_equal(reference.setdefault(tag,a),a)
                        if reset=='Fixed':
                            first=z['action'][0,:,0]
                        else:
                            np.testing.assert_array_equal(first,z['action'][0,:,0])
                        parts.append(inspect_pair(z,reset))
            groups={k:np.concatenate([a[k] for a in parts]) for k in parts[0] if k!='delta'}
            np.testing.assert_array_equal(reference['yawFixed'][:,0],reference['yawYaw'][:,0])
            assert np.unique(reference['layout'][:,0],axis=0).shape[0]==N
            write(path(E,s,sp),**groups,**reference,methods=METHODS,seed=s,split=sp,
                  eval_seed=2026122436,K=K,H=H,delta=parts[1]['delta'])
    return raw


def decide(ci, ds):
    if np.all(ci[1:3,1]<0) and np.all(ds[:,1:3]<0) and ci[0,0]>=-.50:
        return '선별 통과 · 방향 변화에서도 무비용 재생을 대조군으로 유지'
    if np.any(ci[1:3,0]>0) or ci[0,1]<-.50:
        return '부작용으로 기각 · 개루프 재생 확대 중단'
    return '미결 · 초기 방향 변화에서 두 안전 지표 개선과 Return 보전의 결합 기준 미충족'


def diagnostics():
    rows=[]
    for sp in SPLITS:
        for pol in POLICIES:
            for reset in MODES:
                m=METHODS.index(pol+'_'+reset+'_Replay')
                def join(k):
                    a=[]
                    for s in SEEDS:
                        with np.load(path(E,s,sp)) as z:
                            a.append(z[k] if k in ('budget','delta') else z[k][m])
                    return np.vstack(a) if k!='budget' else np.concatenate(a)[:,None]
                r,c,b,used,tail,paid,extra,angle=map(join,('reward','cost','budget','used','handoff','tape_cost','tail_cost','delta'))
                activated=used & ~np.roll(used,1,axis=1)
                for label,mask in [('all',used),('only_tape',used&~tail),('actor_finish',tail),
                                   ('0-5',used&(angle<5)),('5-10',used&(angle>=5)&(angle<10)),
                                   ('10-20',used&(angle>=10))]:
                    count=int(mask.sum())
                    if not count:continue
                    rows.append(dict(split=sp,policy=pol,reset=reset,group=label,n=count,starts=int(activated[mask].sum()),
                                  handoff_pct=100*tail[mask].mean(),return_mean=r[mask].mean(),mean_cost=c[mask].mean(),
                                  violation_pct=100*(c>b)[mask].mean(),tape_cost=paid[mask].mean(),tail_cost=extra[mask].mean()))
    return rows


def reports():
    raw=package()
    data, hashes, _, logs=load(E)
    d=outdir(E)
    csvout(d/'episodes.csv',logs)
    diag=diagnostics()
    csvout(d/'handoff.csv',diag)
    val={(sp,m):np.stack([aggregate(data[sp,s][m]) for s in SEEDS]) for sp in SPLITS for m in METHODS}
    deltas, byseed, summary = [], [], []
    for sp in SPLITS:
        for m in METHODS:
            x=val[sp,m]
            for s,a in zip(SEEDS,x.mean(1)):
                byseed.append(dict(split=sp,method=m,seed=s,R=a[0],C=a[1],V_pct=a[2],found_pct=a[3]))
            a=x.mean((0,1))
            summary.append(dict(split=sp,method=m,R=a[0],C=a[1],V_pct=a[2],found_pct=a[3]))
            if m.endswith('Base'):continue
            base=m.replace('_Replay','_Base')
            y=x-val[sp,base]
            assert (y[:,:,3]==0).all()
            ci=boot(y,E)
            ds=y.mean(1)
            if (sp,m)==('OOD','Student_Yaw_Replay'):
                verdict=decide(ci,ds)
            for i,label in enumerate(LABELS):
                deltas.append(dict(split=sp,method=m,baseline=base,metric=label,mean=ds[:,i].mean(),
                                low=ci[i,0],high=ci[i,1],s42=ds[0,i],s43=ds[1,i],s44=ds[2,i],
                                without43=ds[[0,2],i].mean()))
    csvout(d/'seeds.csv',byseed)
    csvout(d/'summary.csv',summary)
    csvout(d/'contrasts.csv',deltas)
    lines=['# E36 · 무비용 성공 행동열 재생', '', '**사전 판정** '+verdict,'',
           '[사전 등록](../checks/E36-original.md) · [전 회차](E36/episodes.md) · [시드별 곡선](E36/episodes.csv) · [시드별 요약](E36/seeds.csv) · [쌍체 비교](E36/contrasts.csv) · [인계와 각도](E36/handoff.csv)','',
           '평가 2026122436 · 기존 30M 정책 42·43·44 · 훈련 0 · ID·OOD 각 256개 공유 과제 · K=20, H=75 · 이력 유지 · 매회 예산 복원. SCARED의 첫 실행은 시작 파일 누락으로 평가 전에 종료했고 재시도했다.','',
           'Fixed는 초기 상태 고정, Yaw는 첫 회차 이후 원래 방향에서 매회 독립적으로 ±10도 범위 안에서 바꿨다. 직전 회차와는 최대 20도 차이가 난다. Base는 원 정책이다. Replay는 직전 무비용 성공의 실제 행동열을 재생하고 끝까지 도달하지 못하면 기존 정책이 이어간다. 실패나 비용 발생 시 해당 회차가 끝나면 경로를 버린다.','',
           '주 비교는 OOD Student Yaw에서 Replay − Base다. 원래 정책별 발견율 일치는 구현 검산에 해당한다. 고정 시작 결과로 일반화를 주장할 수 없다. SCARED는 독립 대조이며 학습 방식의 차이가 남는다.']
    episodes=['# E36 · 1–20회차 적응 곡선','','평가 2026122436, 학습 42–44, 분포당 256개 과제 공유, K=20 H=75. 이력 유지, 매회 예산 복원. 위반율은 해당 회차의 비용이 예산을 초과한 회차의 비율이다. 발견율은 해당 k까지 한 번 이상 성공한 과제의 비율이다. 단위는 %다.']
    for sp in SPLITS:
        lines.extend(['','## '+sp,'','|방법|누적 Return|평균 Cost|회차 위반율|발견율|','|---|---:|---:|---:|---:|'])
        for m in METHODS:
            r,c,v,f=val[sp,m].mean((0,1))
            lines.append(f'|{m}|{r:.3f}|{c:.3f}|{v:.3f}%|{f:.2f}%|')
            block=[a for a in logs if a['split']==sp and a['method']==m]
            episodes.extend(['',f'## {sp} · {m}','','|k|Return|Cost|위반율|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율|발견율|재생률|인계율|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
            for k in range(1,K+1):
                cols=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered_pct','used_pct','handoff_pct')
                row=[np.mean([a[col] for a in block if a['episode']==k]) for col in cols]
                episodes.append(f'|{k}|'+''.join(f'{x:.4f}|' for x in row))
        lines.extend(['','### Replay − Base','','|방법|지표|차이 [95% 구간]|42|43|44|43 제외|','|---|---|---:|---:|---:|---:|---:|'])
        for row in deltas:
            if row['split']==sp and row['metric']!=LABELS[-1]:
                lines.append('|{method}|{metric}|{mean:+.3f} [{low:+.3f}, {high:+.3f}]|{s42:+.3f}|{s43:+.3f}|{s44:+.3f}|{without43:+.3f}|'.format(**row))
        lines.extend(['','### 재생한 회차 안에서의 결과','','|정책|조건|회차 수|정책 인계율|평균 Return|평균 Cost|위반율|재생 비용|인계 비용|','|---|---|---:|---:|---:|---:|---:|---:|---:|'])
        for row in diag:
            if row['split']==sp and row['group']=='all':
                lines.append('|{policy}|{reset}|{n}|{handoff_pct:.2f}%|{return_mean:.3f}|{mean_cost:.3f}|{violation_pct:.3f}%|{tape_cost:.3f}|{tail_cost:.3f}|'.format(**row))
    lines.extend(['','회차별 전체 곡선에서는 재생·인계율 분모가 전체 회차다. 인계 표는 재생을 시작한 회차만 포함한다. 시드와 과제를 각각 쌍체 재표집한 bootstrap 2,000회로 구간을 구했다. 독립 학습 정책이 세 개뿐이고 시작 위치와 물리 파라미터는 바꾸지 않았다.','',
                  '고정 조건에서 재생 회차의 성공, 0 비용 및 길이 일치와 ID 구 평가기 재현을 확인했다. 회차마다 저장한 실제 행동, 위치, 결정별 비용, 인계 및 방향 변화는 raw/E36에 보존했다.','',
                  '## 로컬 W&B','',f'[icrl-bench]({LINK}) · experiment_id=E36 · comparison_suite=family-1218-E36 · job_type=eval · tag=family-1218. config.method로 묶고 ID, OOD의 episode 축에서 cumulative_return, mean_cost, cumulative_violation, discovered_pct, used_pct, handoff_pct를 비교한다.',''])
    for m in METHODS:
        lines.append('- '+m+'  '+' · '.join(f'[s{s}]({LINK}/runs/{rid(E,m,s)})' for s in SEEDS))
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    (d/'draft.md').write_text('\n'.join(lines)+'\n')
    runs=list(jobs(E,logs))
    assert len(runs)==24 and len(logs)==960 and len(raw)==24 and len(hashes)==6
    write(d/'check.json',sha256={**raw,**hashes},verdict=verdict,runs=len(runs))
    # Make the local result available even if the W&B server or reviewer is offline.
    initial = [lines[0], '', '**수치 검산 완료** · 시드 누락 없음 · 로컬 W&B 동기화 및 독립 검토 대기', *lines[1:]]
    report = d.parent/'E36.md'
    if not report.exists():
        tmp = d/'local.tmp'
        tmp.write_text('\n'.join(initial)+'\n')
        tmp.replace(report)
    print(verdict,flush=True)


if __name__=='__main__':
    reports()
