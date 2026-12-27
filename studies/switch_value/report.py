"""Render complete per-episode reports, then register the verified local completion."""
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json,sys,fcntl
from common import ROOT,REPO,SC,METHODS,SEEDS,INFO_METHODS,digest
from record import runid
import notify_chat as chat

base='http://127.0.0.1:8080/sukchul/icrl-bench'
def stamp():
    return datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
def show(v):
    return '—' if v=='NA' else f'{float(v):.3f}'
def render(exp,db):
    env,k,h,n,es=SC[exp]
    root=ROOT/'reports'/exp
    info=json.loads((root/'verified.json').read_text())
    inf=exp=='E16'
    methods=INFO_METHODS if inf else METHODS
    needed=6 if inf else 9
    assert len(info['manifest'])==needed
    assert all(digest(ROOT/'raw'/f)==d for f,d in info['manifest'].items())
    def read(f):
        with (root/f).open() as inp:
            return list(csv.DictReader(inp))
    summary=read('summary.csv')
    cons=read('contrasts.csv')
    curves=read('curves.csv')
    assert len(curves)==2*len(methods)*4*k and len(summary)==8*len(methods) and len(cons)==2*(len(methods)-1)
    path=ROOT/'reports'/(exp+'.md')
    completed=db.get(exp,{}).get('completed') or stamp()
    lines=[]
    put=lines.append
    def row(*cells):
        put('|'+'|'.join(map(str,cells))+'|')
    def table(s):
        put('')
        cols=s.split('|')
        row(*cols)
        row(*['---']*len(cols))
    def vals(item,fields):
        return [show(item[i]) for i in fields.split()]
    desc={'E13':'30M SCARED에서 6회차만 다른 30M SCARED로 전환했다. 시드 42→43, 43→44, 44→42다. 매회 원래 예산을 복원했다. 교체할 정책도 실제 이력을 읽는다.',
          'E14':'30M FM에서 6회차 첫 81스텝 블록만 30M Direct IP로 전환했다. 목표는 공개했다. 기존 규칙 ID는 재사용하고 배치·행동 난수를 바꿨다.',
          'E15':'Axis Gaussian에서 6회차의 색 선택만 Axis FM으로 전환했다. 추정기와 정책이 함께 바뀐다. 48규칙 × 32반복, 초기 후보 48개다. OOD는 같은 규칙에서 축 제시 순서만 묶어 바꾼 조건이다.'}
    put(f'# {exp} · {env}에서 한 번 전환할 대상 선택')
    put(f'\n**검산 완료 {completed}** · 등록 판정 **{info["verdict"]}** · {needed}/{needed} 분할·시드')
    protocol='20261218_information' if inf else '20261217_switch_value'
    put(f'\n[사전 계획](../../../../research/protocols/{protocol}.md) · [전 회차와 시드]({exp}/curves.csv) · [시드별 최종값]({exp}/summary.csv) · [대조]({exp}/contrasts.csv) · [원자료](../raw/) · [검산]({exp}/verified.json)')
    if inf:
        put(f'\n선행 E15에서 발견한 가설을 새로운 난수로 검증했다. 학습 시드 42·43·44, 평가 {es}, K10 H2. ID와 순서 OOD 각각 48규칙 × 32반복. 이력은 유지하며, OOD는 같은 규칙의 축 제시 순서만 바꾼다. 규칙과 잡음이 짝지어진 두 분할이다.')
        put('\n6회차에 Axis Gaussian의 제안과 Axis FM의 제안을 비교하고, 한 행동 뒤 원래 정책으로 복귀한다. stay는 유지, always는 전원 전환, random25는 무작위 전환 기대값이다. 남은 규칙의 정확한 집합과 알려진 전이표를 사용해 info25는 관측 엔트로피 차이, reward25는 즉시 기대보상 차이 순으로 상위 25%를 전환한다. 동점은 균등 배분한다. 실제 규칙과 실행 후 결과는 분기 선택에 쓰지 않았다.')
        put('\n주 지표는 7~10회 합이다. [선택 확률 중첩](E16/overlap.csv)은 두 선택 확률의 최솟값 합을 총 발동 수로 나눈 값이다. 순서 OOD에서 평균 95.3%가 겹친다. 이 진단은 정확한 후보 집합과 알려진 전이표가 필요하다. 환경 지식이 없는 이력 학습기와 정보 조건이 다르다.')
    else:
        put(f'\n{desc[exp]} 학습 시드 42·43·44, 평가 {es}, 개발 {es-100}, 분할당 시드별 {n}개, K={k}, H={h}. 회차 간 이력을 보존하고 6회차 개입 이후 원 정책으로 복귀한다.')
        put('\n앞 5회 공개 성공·보상·길이와 정의된 비용·예산을 사용했다. 기준 정책 유지(stay), 전원(always), 직전 실패(recent), 최근 5회 중 3회 이상(half) 또는 4회 이상(high) 실패 시 전환한다. 이 세 규칙은 별도 예산 상한이 없다.')
        put('\n25% 대조는 무작위(random25), 실패 횟수(fail25), 유지했을 때 6회차 실패의 로지스틱 예측(risk25), 전환에 따른 남은 Return 차이의 선형 예측(value25), 마지막 회차만 쓰는 차이 예측(last25)이다. 전환 여부는 한 번만 결정한다. 같은 난수로 계산한 두 분기의 전체 결과를 선택 확률로 가중했다. 무작위와 경계 동점은 기대값으로 계산한다. 상위 25%는 오프라인 배치 순위다.')
        put(f'\n[분기별 사후 진단]({exp}/diagnostics.csv) · 표준화·회귀는 개발 자료에만 적합했다. 두 회귀 모두 1/2 계수 규약으로 L2 기울기를 10w로 맞췄다. 선형은 제곱합의 절반, 로지스틱은 교차 엔트로피 합을 사용했다.')
        if exp=='E15':
            put('\n[실행 전 예상 정보량으로 나눈 사후 분석](E15/chemistry.csv) · ID와 순서 OOD는 독립 반복이 아니다. 두 분할은 규칙과 기본 난수를 공유한다. 5·6회 축은 ID에서 전부 다르고 순서 OOD에서 전부 같다.')
        if exp=='E14':
            put('\nOOD에서 앞 5회 모두 실패한 사례가 약 33.5%여서, 동점 처리 후 risk25와 fail25의 과제별 전환 확률이 완전히 일치했다.')
        if exp=='E13':
            put('\n첫 실행은 동일 정책 분기 검사에서 불일치해 제외했다. [시도 1](../attempt1/)을 보존하고 두 정책의 계산 경로를 일치시켜 3시드를 모두 재실행했다.')
    if inf:
        put('\n[사후 10회 합 차이의 구간과 두 기준의 상관](E16/secondary.csv) · info25 − reward25의 전체 누적 차이는 ID −0.050 [−0.254, +0.139], 순서 OOD −0.031 [−0.114, +0.068]이다. 후기 기준 통과로 누적 우위를 주장할 수 없다.')
    if exp=='E13':
        put(f'\n비용·위반율 제한 충족 여부는 {info["safety_guard"]}이다. V는 매회 원 예산보다 큰 비용을 쓴 회차의 비율이다. 비용부터 평균한 뒤 예산과 비교하지 않았다.')
    else:
        put('\n비용과 예산이 없는 환경이다. 대시는 미정의다.')
    review=ROOT/'logs'/f'{exp}-review.txt'
    if review.exists() and review.stat().st_size:
        put(f'\n[독립 검토 원문](../logs/{exp}-review.txt) · 해석과 검산은 [연구 기록](../../../../research/switch_review_20261217.md)에서 확인한다.')
    else:
        put('\n설계 독립 검토 완료. 결과 해석은 독립 검토 대기 중이다.')
    if inf:
        put('\n## 정보량 기준과 대조군의 차이')
        put('\ninfo25에서 대조군을 뺐다. 7~10회 차이의 구간은 규칙과 순서·잡음 축을 5,000회 교차 재표집해 구했다. 시드별 차이도 같은 구간의 누적값이다. 전체 10회 누적도 따로 표시한다.')
        table('분할|대조군|7~10회 차이|95% 구간|시드 42 / 43 / 44|6회차|전체 차이|평균 C 차이|V 차이 %p')
    else:
        put('\n## 전환 이득 예측과 대조군의 차이')
        put('\nvalue25에서 각 대조군을 뺀 결과다. 첫 두 대조가 주 비교다. 같은 과제를 세 시드에 걸쳐 묶어 5,000회 재표집했다. Alchemy는 규칙과 순서·잡음 반복을 교차 재표집했다. 구간은 학습 시드의 불확실성을 포함하지 않는다. 이후 차이에 정보의 가치만 반영된다고 볼 수 없다.')
        table('분할|대조군|누적 R 차이|95% 구간|시드 42 / 43 / 44|6회차|7~K 합|평균 C 차이|V 차이 %p')
    for sp in ['ID','OOD']:
        for b in ['random25','reward25','stay','always'] if inf else ['random25','fail25','risk25','last25','stay','always','recent','half','high']:
            c=next(x for x in cons if x['split']==sp and x['baseline']==b)
            row(sp,b,show(c['delta']),' ~ '.join(vals(c,'low high')),' / '.join(vals(c,'s42 s43 s44')),*vals(c,'immediate total cost violation' if inf else 'immediate later cost violation'))
    for sp in ['ID','OOD']:
        put(f'\n## {sp} 최종 결과')
        table('방법|전환 %|누적 Return|누적 Cost|평균 Cost|회차 위반율 %|6회 Return|7~K 합')
        for r in summary:
            if r['split']==sp and r['seed']=='mean':
                row(r['method'],*vals(r,'switch_pct cumulative_return cumulative_cost mean_cost cumulative_violation ep6 later'))
    put('\n## 로컬 W&B에서 보기')
    receipts=ROOT/'reports/wandb'
    done=sum((receipts/(runid(exp,m,s)+'.json')).exists() for m in methods for s in SEEDS)
    put(f'\n[프로젝트]({base})에서 config.comparison_suite = {exp}-switch-1217, Job Type = diagnostic, 태그 switch-value로 선택한다. config.method로 묶는다. ID/episode 또는 OOD/episode를 가로축으로 두고 같은 분할의 cumulative_return, switch_pct, 예산이 있을 때 mean_cost, cumulative_violation을 비교한다. 업로드 검산 {done}/{3*len(methods)}개.')
    table('방법|시드 42|시드 43|시드 44')
    for m in methods:
        row(m,*[f'[s{s}]({base}/runs/{runid(exp,m,s)})' for s in SEEDS])
    for sp in ['ID','OOD']:
        put(f'\n## {sp} 전체 적응 곡선')
        table('방법|k|Return|Cost|위반율 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율 %')
        for r in curves:
            if r['seed']=='mean' and r['split']==sp:
                row(r['method'],r['k'],*vals(r,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation'))
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(path)
    db[exp]=dict(completed=completed,verified=needed,target=needed,file='reports/'+path.name)

if __name__=='__main__':
    with (ROOT/'refresh.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        db=chat.load(ROOT/'ready.json')
        for exp in sys.argv[1:]:
            render(exp,db)
        chat.store(ROOT/'ready.json',db)
        (ROOT/'REPORTS.md').write_text('# 단일 전환 대조\n\n[E13–E15 등록 기준](../../../research/protocols/20261217_switch_value.md) · [E16 등록 기준](../../../research/protocols/20261218_information.md)\n\n'+
           '\n'.join(f'- [{k} · {SC[k][0]}]({v["file"]}) · {v["completed"]}' for k,v in sorted(db.items()))+'\n')
