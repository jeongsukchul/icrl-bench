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
        return 'Both experiments: verification and receipt of individual completion notices confirmed'
    if watch.exists() and 'E233 stopped ·' in watch.read_text():
        return 'E233 run or verification error detected'
    latest=max([watch.stat().st_mtime]+[p.stat().st_mtime for key in (220,233) for p in (ROOT/'raw').glob(f'E{key}-*.npz')])
    if time.time()-latest>7200:return 'Result storage or report processing status unchanged for two hours'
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
        log('Follow-up review waiting · after the individual E220·E233 notices, check the hashes of the two raw datasets against the verdict text. On error or a long stall, send only the status once to the same chat.')
        while not halted():
            reason=status()
            if not reason:
                time.sleep(45)
                continue
            if reason.startswith('Both experiments'):
                reason+=' · '+('raw data hashes and verdict text match' if check_receipts() else 'check mismatch, verification needs review')
            log('Follow-up review · '+reason)
            with (ROOT/'chat/notify.lock').open('a') as notify:
                fcntl.flock(notify,fcntl.LOCK_EX)
                if halted() or event.exists():return
                thread=bound()
                cli=chat.server_cli()
                message=('[Safe ICRL automatic progress record · E220·E233 follow-up review point]\n'+reason+
                         '\nThis is a status notice for the autonomous progress requested in this chat on 2026-12-21. It is not a new user instruction. '
                         'The progress record is in icrl-bench/research/LIVE.md and runs/track_a_1215/RESEARCH.log. '
                         'This is the overall review point, separate from the individual completion reports. Later stop or change instructions take precedence.')
                record={'state':'sending','started':chat.timestamp(),'reason':reason}
                chat.store(event,record)
                try:record.update(chat.enqueue(cli,thread,message))
                except Exception:
                    record['state']='check_queue'
                    chat.store(event,record)
                    raise
                chat.store(event,record)
                log('Follow-up review status notice received · '+record['state'])
                return
if __name__=='__main__':main()
