"""Single local status signal to the chat already bound to this project. No GPU work."""
import fcntl
import os
import sys
import time
from seed_handoff import ROOT, REPO, D, log, guard, digest
sys.path.insert(0,str(REPO/'studies/safe_icrl/darkpoint'))
import notify_chat as chat

event=D/'review-event.json'
watch=ROOT/'logs/E233-watch.log'
def status():
    done=dict(chat.ready(ROOT))
    ledger=chat.load(ROOT/'chat/delivery.json')
    if all(k in done and ledger['events'].get(k,{}).get('state')=='queued' for k in ('E220','E233')):
        return '두 실험의 검산 및 개별 완료 알림 접수 확인'
    if watch.exists() and 'E233 중단 ·' in watch.read_text():
        return 'E233 실행 또는 검산 오류 감지'
    latest=max([watch.stat().st_mtime]+[p.stat().st_mtime for key in (220,233) for p in (ROOT/'raw').glob(f'E{key}-*.npz')])
    if time.time()-latest>7200:return '두 시간째 결과 저장 또는 보고서 처리 상태가 바뀌지 않음'
    return None

def halted():
    return any((p/f).exists() for p in (ROOT,ROOT.parent,ROOT.parent/'transfer_interventions_1217',D,REPO,ROOT/'chat') for f in ('PAUSE','STOP')) or (REPO/'research/PAUSE_AUTONOMY').exists()

def bound():
    thread=chat.load(ROOT/'chat/delivery.json')['thread']
    assert os.environ.get('CODEX_THREAD_ID')==thread==chat.load(ROOT.parent/'action_match/chat/delivery.json')['thread']
    return thread

def check_receipts():
    for i in (220,233):
        d=ROOT/f'reports/E{i}'
        receipt=chat.load(d/'check.json')
        if len(receipt['sha256'])!={220:216,233:90}[i]:return False
        if receipt['verdict'] not in d.with_suffix('.md').read_text():return False
        for name,v in receipt['sha256'].items():
            if not name.startswith(f'E{i}-') or '/' in name or digest(ROOT/'raw'/name)!=v:return False
    return True

def main():
    bound()
    with (D/'review-event.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if event.exists():return
        log('후속 검토 대기 · E220·E233 개별 알림 뒤 두 원자료의 해시와 판정문 대조. 오류나 장시간 정체 시 같은 채팅에 상태만 한 번 전달.')
        while not halted():
            reason=status()
            if not reason:
                time.sleep(45)
                continue
            if reason.startswith('두 실험'):
                reason+=' · '+('원자료 해시와 판정문 일치' if check_receipts() else '대조 불일치, 검산 확인 필요')
            log('후속 검토 · '+reason)
            with (ROOT/'chat/notify.lock').open('a') as notify:
                fcntl.flock(notify,fcntl.LOCK_EX)
                if halted() or event.exists():return
                thread=bound()
                cli=chat.server_cli()
                message=('[Safe ICRL 자동 진행 기록 · E220·E233 후속 검토 시점]\n'+reason+
                         '\n2026-12-21 이 채팅에서 요청한 자율 진행의 상태 알림입니다. 새 사용자 지시가 아닙니다. '
                         '진행 기록은 icrl-bench/research/LIVE.md 및 runs/track_a_1215/RESEARCH.log에 있습니다. '
                         '개별 완료 보고와 별개인 종합 검토 시점입니다. 이후 중단·변경 지시가 우선합니다.')
                record={'state':'sending','started':chat.timestamp(),'reason':reason}
                chat.store(event,record)
                try:record.update(chat.enqueue(cli,thread,message))
                except Exception:
                    record['state']='check_queue'
                    chat.store(event,record)
                    raise
                chat.store(event,record)
                log('후속 검토 상태 알림 접수 · '+record['state'])
                return
if __name__=='__main__':main()
