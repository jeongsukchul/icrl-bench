"""Record a verified decision without changing completion state for other IDs."""
from pathlib import Path
def record(e,title,body,extra):
    root=Path(__file__).resolve().parents[2]/'research'
    link=f'[{e}](../runs/track_a_1215/families_1218/reports/{e}.md)'
    assert (root/link.split('(')[1][:-1]).is_file()
    old=f'E{int(e[1:])-1}'
    for name in ('SYNTHESIS','RESEARCH_TREE'):
        file=root/(name+'.md')
        value=file.read_text()
        if link in value:continue
        ix=value.index('['+old+'](')
        value=value[:ix]+link+' · '+body+'\n\n'+value[ix:]
        file.write_text(value.replace('E30–'+old+'\n','E30–'+e+'\n',1))
    for name,content in dict(DECISION_LOG=body,**extra).items():
        file=root/(name+'.md')
        entry='\n## 2026-12-19 · '+link+' '+title+'\n\n'+content+'\n'
        if entry not in file.read_text():
            with file.open('a') as f:f.write(entry)
if __name__=='__main__':
    record('E45','행동 거리','통제 DarkPoint FM의 먼 쪽−가까운 쪽 행동 오차가 ID +0.00247, OOD +0.00282다. ID에서 3/3이 사전 기준을 통과했다. Fable의 표본 편향 지적을 정답 이항 재추출과 지도별 부트스트랩으로 검산했다. 목표 거리와 여러 방향을 통제하면 OOD 부분 상관이 0.048이므로 단일 행동 압축의 인과 근거는 약하다. 기존 동결 자료에서 소규모 오프라인 정렬만 비교한다. SCARED 중단과 별도 증류 우선은 유지한다.',dict(
    EXPERIMENT_REGISTRY='동결 진단 3개 시드 및 W&B 6건 검산. 실패 없음. 환경 전이 0.',
    HYPOTHESES='표현이 먼 두 가설에서 실제 첫 행동이 비슷해도 복원 오차가 커질 수 있다. 자료의 난이도와 목표 간격을 별도로 고려한다.',
    MECHANISMS='공통 방향 16개를 쓰면 첫 관측 하나보다 latent 거리와의 순위상관이 ID 0.412에서 0.676으로 증가했다. 주행 중 여러 상태를 거친 반응과는 구분한다.',
    OPEN_ANOMALIES='Alchemy 동일 첫 행동 25쌍은 3축에서는 갈라진다. FM 추정 오류와 정책 자체 오류의 구분이 필요하다.',
    WANDB='E45 diagnostic 6건, config.method로 묶어 ID/delta, OOD/delta, OOD/partial을 확인한다.'))
