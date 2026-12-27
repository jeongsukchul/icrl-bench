"""Local review signal for explicitly enrolled main studies, separate from the one-shot report."""
import hashlib,fcntl,os,sys,time,json,re
from pathlib import Path
P=Path(__file__).resolve().parent
REPO=P.parents[1]
ROOT=REPO/'runs/track_a_1215/families_1218'
sys.path.insert(0,str(REPO/'studies/safe_icrl/darkpoint'))
import notify_chat as chat
QUEUE=ROOT/'chat/main-review'
def log(msg):
    line=time.strftime('%Y-%m-%d %H:%M:%S KST')+' | '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def paused(d=ROOT):
    return (REPO/'research/PAUSE_AUTONOMY').exists() or any((p/k).exists() for p in [ROOT,REPO,ROOT/'chat',ROOT.parent,d] for k in ('STOP','PAUSE'))
def bound():
    thread=chat.load(ROOT/'chat/delivery.json')['thread']
    assert thread==os.environ['CODEX_THREAD_ID']==chat.load(ROOT.parent/'action_match/chat/delivery.json')['thread']
    return thread
# These archived checks also cover reused controls. Pin the full receipt so
# new studies cannot authorize foreign files by adding a foreign prefix.
SHARED_RECEIPTS = {
    'E144': '082ce3fb1f3274bb8a89e56dc3fd843884a5a34f4b7761ccc16e62e7b76d486b',
    'E147': 'a38ad3499894ef51583da81278b18a9af696a9c87ccf060c8b9086e682d82719',
    'E150': '82abc37d2b21ab37958212c9e3bb5e2db8e1019d46ae513f056a4a7a0ddacd60',
}

def status(key,cfg):
    d=ROOT/'reports'/key
    report=d.with_suffix('.md')
    ledger=chat.load(ROOT/'chat/delivery.json')['events'].get(key,{})
    if ledger.get('state') in ('queued','queued_with_warning') and report.exists():
        raw_check=(d/'check.json').read_bytes()
        check=json.loads(raw_check)
        shared=key in SHARED_RECEIPTS
        if shared and hashlib.sha256(raw_check).hexdigest()!=SHARED_RECEIPTS[key]:
            return '과거 공동 검산 기록 불일치'
        if not check['sha256'] or check['verdict'] not in report.read_text():return '판정문 대조 실패'
        for name,v in check['sha256'].items():
            if Path(name).name!=name or (not shared and not name.startswith(key+'-')):
                return '원자료 경로 확인 필요'
            if hashlib.sha256((ROOT/'raw'/name).read_bytes()).hexdigest()!=v:return '원자료 해시 불일치'
        return '개별 보고 알림 접수 및 원자료 해시·판정문 대조 완료'
    last=ROOT/'logs'/(key+'-pipeline.log')
    if last.exists() and 'Traceback (most recent call last)' in last.read_text(errors='ignore') and not report.exists():return '평가 또는 검산 오류 감지'
    pid=cfg.get('pid')
    if pid and not Path(f'/proc/{int(pid)}').exists() and time.time()-cfg['since']>180:
        if not report.exists():return '실행 프로세스 종료 후 보고서 미확인'
        if time.time()-report.stat().st_mtime>180:return '검산 후 개별 완료 알림 접수 미확인'
    if last.exists() and time.time()-last.stat().st_mtime>5400:return '90분 이상 진행 기록 정체'
    return None
def signal(key,cfg):
    d=ROOT/'reports'/key
    target=QUEUE/(key+'.receipt')
    if paused(d) or target.exists():return
    why=status(key,cfg)
    if not why:return
    with (ROOT/'chat/notify.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if paused(d) or target.exists():return
        thread=bound();cli=chat.server_cli()
        text=(f'[Safe ICRL 자동 진행 기록 · {key} 메인 연구 검토 시점]\n{why}. '
              '개별 결과 요약과 별개인 자율 연구 상태 알림이며 새 사용자 지시가 아닙니다. '
              '기존 사용자 요청 범위는 결과 분석, 경쟁 가설 및 중단 기준 검토, 근거가 있는 후속 실험과 검토 연결, 진행 기록입니다. '
              '판정 자체는 새 실행 권한이 아니며 최신 중단·변경 지시가 우선합니다. 기록은 icrl-bench/research/LIVE.md 및 runs/track_a_1215/RESEARCH.log에 있습니다.')
        receipt=dict(state='sending',started=chat.timestamp(),status=why)
        chat.store(target,receipt)
        try:receipt.update(chat.enqueue(cli,thread,text))
        except Exception:
            receipt['state']='check_queue';chat.store(target,receipt);raise
        chat.store(target,receipt)
        log(key+' 별도 종합 검토 시점 전달 '+receipt['state'])
def watch():
    with (QUEUE/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('메인 연구 검토 감시 시작 · 등록된 실험에 한해 완료·오류·정체 중 한 번만 전달. 실행 권한 없음.')
        while not paused():
            for request in QUEUE.glob('E*.json'):
                key=request.stem
                if not re.fullmatch('E[0-9]+',key) or (QUEUE/(key+'.receipt')).exists():continue
                try:signal(key,chat.load(request))
                except Exception as exc:log(key+' 검토 신호 오류 '+type(exc).__name__)
            time.sleep(45)
        log('중단 표시 확인, 메인 검토 감시 종료')
if __name__=='__main__':
    bound();QUEUE.mkdir(exist_ok=True)
    if sys.argv[1]=='watch':watch()
    elif sys.argv[1]=='enroll':
        key=sys.argv[2]
        assert re.fullmatch('E[0-9]+',key) and not paused(ROOT/'reports'/key)
        assert (ROOT/'reports'/key/'manifest.json').exists() and not (ROOT/'reports'/f'{key}.md').exists()
        with (QUEUE/f'{key}.json').open('x') as f:json.dump(dict(since=time.time(),pid=int(sys.argv[3])),f)
        log(key+' 완료 후 별도 검토 등록')
