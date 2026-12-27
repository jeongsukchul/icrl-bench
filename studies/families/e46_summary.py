from e46_report import *
dest=outdir('E46')

def score(a,m,sp,metric='score'):
    return np.asarray([job(a,m,s)[1][-1][sp+'/'+metric] for s in SEEDS])
def paired_ci(sp):
    # Reuse the same resampled map for all seeds and both conditions.
    delta=[]
    for s in SEEDS:
        ix=np.arange(320)//32%2==SP.index(sp)
        x,y=[np.load(raw(a,'FM',s))['score'][ix].mean(1) for a in ['BC','Multi']]
        delta.append(y-x)
    g=np.random.default_rng(2026122446)
    return np.quantile(np.mean(delta,0)[g.integers(160,size=(2000,160))].mean(1),[.025,.975])
def main():
    with (dest/'geometry.csv').open() as f:g=list(csv.DictReader(f))
    assert len(g)==36
    assert (dest/'by_seed.csv').is_file()
    with (dest/'by_seed.csv').open() as f: assert len(list(csv.DictReader(f)))==54
    b,u=[np.stack([score(a,'FM',sp) for sp in SP]) for a in ('BC','Multi')]
    improvement=1-u.mean(1)/b.mean(1)
    wins=(u<b).sum(1)
    harm={k:[(score('Multi','FM',sp,k)-score('BC','FM',sp,k)).mean() for sp in SP] for k in ['actor_mse','cost_mse']}
    fail=max(harm['actor_mse'])>.002 or max(harm['cost_mse'])>.02
    passed=improvement[0]>=.10 and improvement[1]>=0 and wins[0]>=2 and not fail
    verdict='후속 검증 후보' if passed else '해당 정렬 구성 기각' if fail or max(improvement)<=0 else '미결'
    lines=['# E46 · 행동 거리로 정렬한 Teacher와 Student의 분포 복원','',
          f'**{verdict}**. Multi FM의 BC FM 대비 오차 감소율은 ID {improvement[0]:+.2%}, OOD {improvement[1]:+.2%}다. 각각 {wins[0]}/3, {wins[1]}/3 시드에서 오차가 줄었다. ID 10% 이상과 OOD 비악화, ID 2시드 이상, 정답 코드 행동 및 비용 추정 보존을 사전 조건으로 삼았다.',
          f"정답 코드 행동 MSE 변화 ID {harm['actor_mse'][0]:+.6f}, OOD {harm['actor_mse'][1]:+.6f} (상한 +0.002). 표준화 Vcost MSE 변화 ID {harm['cost_mse'][0]:+.6f}, OOD {harm['cost_mse'][1]:+.6f} (상한 +0.02).",
          '', '## 주 비교 · FM 표본 행동 오차','',
          '|시드|BC ID|Multi ID|BC OOD|Multi OOD|','|---|---:|---:|---:|---:|']
    for i,s in enumerate(SEEDS):lines.append(f'|{s}|{b[0,i]:.6f}|{u[0,i]:.6f}|{b[1,i]:.6f}|{u[1,i]:.6f}|')
    for sp in SP:
        lo,hi=paired_ci(sp)
        lines.append(f'\n{sp} Multi−BC 평균 차이의 보조 구간 [{lo:+.6f}, {hi:+.6f}]. 지도 단위 2,000회 부트스트랩, 학습 시드 3개 고정이다.')
    lines+=['','## 오프라인 진단','',
            '오차가 작을수록 두 정답 행동의 균등분포에 가깝다. FM Euler 16의 128개 행동을 개별로 보존했다. 각 정답에 64개씩 비용이 최소가 되도록 배정한 좌표당 제곱오차다. Point는 한 행동으로 두 답을 모두 맞혀야 하므로 목적상 불리하다. 추정기 안에서 정렬 효과를 비교한다.','',
            'Original은 기존 Teacher를 고정하고 추정기만 새로 학습했다. BC는 무정렬 재증류다. Single은 지도마다 고정한 한 방향으로 z를 정렬하고 Multi는 16방향의 평균 행동 제곱거리를 쓴다. Cost는 Multi와 동결 비용 V 거리를 반반으로 섞는다. Local은 현재 관측이 들어간 actor의 첫 은닉층 u에 거리 손실을 가한다. encoder에도 그 기울기가 흐른다.',
            '','마지막 두 ρ는 사후 검산이다. 기존 Teacher의 16방향 행동 거리와 새 z 거리, 첫 관측 행동 거리와 u 거리의 Spearman이다. 정답 코드 열은 원본 Teacher의 실제 명령과 비용 예측에 대한 각각의 MSE다. 비용값은 학습 지도 기준으로 표준화했다.']
    for sp in SP:
        lines+=['',f'### {sp}','','|표현|Point|Gaussian|FM|정답 코드 행동|정답 코드 비용 V|z ρ|u ρ|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for a in ARM:
            vals=[score(a,m,sp).mean() for m in EST]+[score(a,'FM',sp,k).mean() for k in ['actor_mse','cost_mse']]
            corrs=[np.mean([float(row[k]) for row in g if row['split']==sp and row['arm']==a]) for k in ['z_vs_16','u_vs_one']]
            lines.append(f'|{a}|'+''.join(f'{v:.6f}|' for v in vals)+''.join(f'{v:.3f}|' for v in corrs))
    lines+=['','## 범위와 재현','',
      '학습 시드 42–44, 시드당 저장 지도 1,024장과 검증 256장. 평가 2026121791–95, E45와 같은 ID 160장, OOD 160장, 지도당 남은 두 방향 6쌍. 실제 첫 자세에서만 검사했다. 16개 방위각은 시간 순서나 독립 과제가 아니다. 목표와 위험 8개를 모두 사용하며 추정기는 공개 목표 절댓값과 위험 좌표, 남은 방향 마스크를 받는다. 실제 이력으로 마스크를 추론하는 문제는 제외했다.',
      '새 Teacher 15개 × 1,200회, 각 배치 64지도 × 4방향. 추정기 54개 × 1,600회 × 256개 표본. 같은 학습 지도와 난수로 비교했고 마지막 모델을 저장했다. 온라인 전이 0. 실제 Return·Cost·위반율을 측정하지 않았다. 예측 V는 비용 관측과 다르다.',
      '검산에서 모든 배정 비용을 두 정답을 잇는 방향으로 사영해 다시 정렬했다. 일부는 선형 배정도 대조했다. 첫 실행에서 저장 예산과의 float32 비교 허용치 문제로 3시드가 업데이트 전에 멈췄다. 최대 차이 5.97e−8 이하를 확인하고 허용치를 조정했다. Point의 동일 입력 부동소수점 편차는 1e−6 미만이었다. 이 검산에서는 모델을 다시 학습하지 않았다.',
      '', '[시드별 오차](E46/by_seed.csv) · [표현 거리](E46/geometry.csv) · [모델](../models/E46/) · [원자료](../raw/) · [선행 근거](E45.md)',
      '', 'W&B에서 config.estimator=FM, config.representation=BC 또는 Multi를 고른다. updates에 따른 train/loss, validation/loss와 ID/score, OOD/score를 비교한다. 같은 Teacher 곡선이 추정기마다 공유된다.']
    report('E46',lines,verdict,[raw(*k) for k in KEYS],jobs46)
if __name__=='__main__':main()
