"""Use only the existing notification service and a fresh ledger for this experiment suite."""
import sys,fcntl
from common import ROOT, REPO
sys.path.insert(0,str(REPO/'studies/safe_icrl/darkpoint'))
import notify_chat as service

if __name__=='__main__':
    source=ROOT.parent/'transfer_interventions_1217/synthesis/chat/delivery.json'
    with (ROOT/'chat/notify.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        target=service.load(source)['thread']
        if service.load(ROOT/'chat/delivery.json')['thread']!=target:
            raise RuntimeError('Unexpected chat binding')
        with (ROOT/'refresh.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_SH)
            service.tick(ROOT)
