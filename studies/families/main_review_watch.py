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
            return 'past shared verification record mismatch'
        if not check['sha256'] or check['verdict'] not in report.read_text():return 'Verdict text check failed'
        for name,v in check['sha256'].items():
            if Path(name).name!=name or (not shared and not name.startswith(key+'-')):
                return 'raw-data path needs checking'
            if hashlib.sha256((ROOT/'raw'/name).read_bytes()).hexdigest()!=v:return 'raw-data hash mismatch'
        return 'Individual report notice received and raw data hash·verdict text cross-check complete'
    last=ROOT/'logs'/(key+'-pipeline.log')
    if last.exists() and 'Traceback (most recent call last)' in last.read_text(errors='ignore') and not report.exists():return 'Evaluation or verification error detected'
    pid=cfg.get('pid')
    if pid and not Path(f'/proc/{int(pid)}').exists() and time.time()-cfg['since']>180:
        if not report.exists():return 'Report unverified after the run process ended'
        if time.time()-report.stat().st_mtime>180:return 'Receipt of the individual completion notice unverified after verification'
    if last.exists() and time.time()-last.stat().st_mtime>5400:return 'Progress record stalled for 90 minutes or more'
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
        text=(f'[Safe ICRL automatic progress record · {key} main study review point]\n{why}. '
              'This is an autonomous research status notice separate from the individual result summary and is not a new user instruction. '
              'The scope of the existing user request is result analysis, review of competing hypotheses and stopping criteria, linking evidence-based follow-up experiments and reviews, and progress records. '
              'The verdict itself is not new permission to run, and the latest stop or change instructions take precedence. Records are in icrl-bench/research/LIVE.md and runs/track_a_1215/RESEARCH.log.')
        receipt=dict(state='sending',started=chat.timestamp(),status=why)
        chat.store(target,receipt)
        try:receipt.update(chat.enqueue(cli,thread,text))
        except Exception:
            receipt['state']='check_queue';chat.store(target,receipt);raise
        chat.store(target,receipt)
        log(key+' separate overall review point delivered '+receipt['state'])
def watch():
    with (QUEUE/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('Main study review watch started · for registered experiments only, deliver once on completion, error or stall. No permission to run.')
        while not paused():
            for request in QUEUE.glob('E*.json'):
                key=request.stem
                if not re.fullmatch('E[0-9]+',key) or (QUEUE/(key+'.receipt')).exists():continue
                try:signal(key,chat.load(request))
                except Exception as exc:log(key+' review signal error '+type(exc).__name__)
            time.sleep(45)
        log('Stop marker confirmed, main review watch finished')
if __name__=='__main__':
    bound();QUEUE.mkdir(exist_ok=True)
    if sys.argv[1]=='watch':watch()
    elif sys.argv[1]=='enroll':
        key=sys.argv[2]
        assert re.fullmatch('E[0-9]+',key) and not paused(ROOT/'reports'/key)
        assert (ROOT/'reports'/key/'manifest.json').exists() and not (ROOT/'reports'/f'{key}.md').exists()
        with (QUEUE/f'{key}.json').open('x') as f:json.dump(dict(since=time.time(),pid=int(sys.argv[3])),f)
        log(key+' separate review registered after completion')
