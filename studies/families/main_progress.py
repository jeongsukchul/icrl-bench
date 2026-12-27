"""Live, read-only reconciliation of dispatch, recovery, reports and paired arrays."""
from fixed_trial import *
from main_dispatch import L,D,J,key
from main_review_watch import log
import fcntl
from pathlib import Path
def put(p,txt):
    tmp=p.with_suffix('.pending')
    tmp.write_text(txt+'\n');tmp.replace(p)
def audit(i,c):
    d=out(i)
    check=read(d/'check.json')
    report=d.with_suffix('.md').read_text()
    assert check['verdict'] in report and len(check['sha256'])==54
    stats=read(d/'stats.json')
    assert stats['verdict']==check['verdict']
    for m in ARMS:
        for sp in SPLITS:
            vals=[]
            for s in c['seeds']:
                for t in c['seeds']:
                    f=path(i,m,s,t,sp)
                    assert digest(f)==check['sha256'][f.name]
                    with np.load(f) as z:
                        assert z['protocol']==c['protocol'] and z['eval_seed']==c['eval_seed']
                        vals.append(z['success'][:,1].astype(float))
            x=np.array(vals).reshape(3,3,-1)
            estimate=(3*x.trace(axis1=0,axis2=1)-x.sum((0,1))).mean()*100/6
            np.testing.assert_allclose(estimate,stats['stats'][m][sp]['delta'],rtol=0,atol=1e-9)
    return stats
def overview(cfg,cache,started):
    state=read(J)
    rows=['# 메인 연구 현황','',time.strftime('%F %T KST')+' · [등록 조건](../E242/registered.md) · [실행 기록](../../../RESEARCH.log) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
          'CPU · [E241 Door 검증기 전이](../E241.md) 검산 완료. [혼합 · 휴리스틱 포함] [휴리스틱] 접촉 기록의 실제 변위와 후보의 예측 차이로 4개 중 하나를 선택했다. [정답 참조] 대상 링크와 관절 기반 변위.','',
          'GPU · [혼합 · 휴리스틱 포함] [휴리스틱] 첫 회차 뒤 동일 방법의 다른 시드로 한 번 교체한다. 1회차 성공과 관계없이 전 과제를 비교한다. 한 방법은 18개 원자료, 한 실험은 54개다. 각 완료는 원자료 해시와 두 번째 회차의 모든 대조 재계산 후 표시한다.','',
          '|실험|과제|ASTEROID|DPT|FM|상태|','|---|---|---|---|---|---|']
    current=[];done=0;events=0;flag=[];summary=[]
    ledger=read(ROOT/'chat/delivery.json')['events']
    for i,c in cfg.items():
        d=out(i);title=c['comparison_suite'].split()[0];fin=d.with_suffix('.md').exists()
        if fin and i not in cache:
            cache[i]=audit(i,guard(i))
            log(f'E{i} 54개 해시와 3×3 대조 독립 산식 일치 · '+cache[i]['verdict'])
        if fin:
            delivered=ledger.get(f'E{i}',{}).get('state') in ('queued','queued_with_warning')
            events+=int(delivered)
            st=f'[검산 완료](../E{i}.md)'+(' · 알림 접수' if delivered else ' · 알림 확인 중')
            if i==244:st+=' · [복구 기록](../E244/technical.md)'
            stats=cache[i]['stats']
            summary.append('|'+title+'|'+'|'.join('%+.2f'%stats[m]['OOD']['delta'] for m in ARMS)+'|'+cache[i]['verdict']+'|')
        else:st='중단 표시' if paused(i) else '진행 또는 대기'
        cells=[]
        for m in ARMS:
            item=state.get(key(i,m),{})
            files=[path(i,m,*a) for a in pairs(c) if path(i,m,*a).exists()]
            cnt=len(files);done+=cnt
            if fin or cnt==18:cells.append('18/18');continue
            stage=item.get('state','대기')
            if stage in ('실행','격리'):
                if stage=='격리' or not Path('/proc/'+str(item.get('pid',-1))).exists():
                    stage='확인 필요';flag.append(key(i,m))
                elif files and time.time()-max(f.stat().st_mtime for f in files)>1800:
                    stage='30분간 파일 없음';flag.append(key(i,m))
                else:current.append(m+' '+item['device'])
            cells.append(f"{stage} {item.get('device','')} {cnt}/18")
        if not fin and state.get(key(i,'report'),{}).get('state')=='격리':flag.append(key(i,'report'))
        rows.append('|'+ '|'.join([f'[E{i}](../E{i}/manifest.json)',title,*cells,st])+'|')
    rows+=['',f'검산 {len(cache)}/8 · 알림 접수 {events}/8 · 저장 {done}/432 · 확인 필요 {flag or "없음"}','',
           '## OOD 2회차 성공률 차이 (%p, 유지−교체)','',
           '|과제|ASTEROID|DPT|FM|등록된 주판정|','|---|---|---|---|---|',*summary,'',
           '기존 과제와 학습 시드 재사용. 과제별 누적 Return·평균 Cost·회차 위반율, 정의 여부 및 전 회차 표는 각 보고서에 있다. 판정은 다음 연구의 자동 승인으로 쓰지 않는다.']
    put(D/'overview.md','\n'.join(rows))
    if time.time()-started>300:log(f'메인 {done}/432 저장 · {len(cache)}/8 검산 · {events}/8 알림 접수 · 실행 {current} · 확인 필요 {flag}');started=time.time()
    return started,events
if __name__=='__main__':
    with (D/'overview.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cache={};started=0;cfg={i:read(out(i)/'manifest.json') for i in BASE}
        while not (REPO/'research/PAUSE_AUTONOMY').exists():
            started,n=overview(cfg,cache,started)
            if n==len(cfg) or sys.argv[1:]!=['watch']:break
            if not Path('/proc/'+(L/'main-dispatch.pid').read_text().strip()).exists() and time.time()-J.stat().st_mtime>300:
                log('배정기 종료, 진행표에서 미전달·미완료 확인 필요');break
            time.sleep(30)
