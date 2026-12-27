"""Finalize each fully paired result independently. Advisory lock prevents duplicate watchers."""
import fcntl
import os
import json
import subprocess
import time
from control_queue import ROOT, SOURCE, LOG, P, SEEDS, done, note

if __name__=='__main__':
    assert os.environ['CODEX_THREAD_ID']==json.loads((ROOT/'chat/delivery.json').read_text())['thread']
    lock=(LOG/'control-watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    children={}
    retry={}
    while True:
        for i,worker in list(children.items()):
            if worker.poll() is not None:
                note(i,'finalize exit',worker.returncode)
                if worker.returncode:
                    retry[i]=time.time()+90
                del children[i]
        ready=json.loads((ROOT/'ready.json').read_text())
        pending=[i for i in SOURCE if f'E{i}' not in ready]
        if not pending and not children:
            break
        for i in pending:
            if i in children or time.time()<retry.get(i,0) or not all(done(i,s) for s in SEEDS):
                continue
            with (LOG/f'E{i}-finish.log').open('a') as log:
                note(i,'verify')
                children[i]=subprocess.Popen(['bash',str(P/'control_finish.sh'),str(i)],stdout=log,stderr=log)
        time.sleep(10)
