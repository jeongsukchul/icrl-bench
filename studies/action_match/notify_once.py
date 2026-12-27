"""The existing study service and current authorized thread binding. No periodic messages."""
import fcntl,sys,os
from settings import D, ROOT, OLD as BASE, read
sys.path.insert(0,str(D))
import notify_chat as chat
if __name__=='__main__':
    assert read(ROOT/'chat/delivery.json')['thread']==read(BASE/'chat/delivery.json')['thread']==os.environ['CODEX_THREAD_ID']
    with (ROOT/'chat/notify.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        chat.tick(ROOT)
