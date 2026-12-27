"""Bounded E18 dispatch. A registered E10 gets priority on new device claims."""
import fcntl
import os
import subprocess as sub
import sys
import time
import traceback

from paths import ROOT, REPO, HERE, SEEDS, SPLITS, raw, read
from dispatch import free, now, store, review

STATUS = ROOT/'E18-status.json'
LOG = ROOT/'logs'
PLAN = REPO/'research/protocols/20261218_handoff.md'
SEEDS18 = tuple(SEEDS['E18'])
STOP = (ROOT/'STOP', ROOT/'E18-stop')


def status(stage, **values):
    store(STATUS,dict(updated=now(),stage=stage,**values))


def stopped():
    return any(p.exists() for p in STOP)


def launch():
    children = {}
    failed = {}
    last = {}
    while not stopped():
        for s,p in list(children.items()):
            rc = p.poll()
            if rc is not None:
                last[s].with_suffix('.rc').write_text(str(rc)+'\n')
                del children[s]
        done = [s for s in SEEDS18 if all(raw('E18',s,sp).exists() for sp in SPLITS)]
        if len(done)==len(SEEDS18) and not children:
            return True
        waiting,active = [],{}
        for s in SEEDS18:
            if s in done: continue
            logs = sorted(LOG.glob(f'E18-{s}-*.log'))
            if logs:
                latest = logs[-1]
                text = latest.read_text()
                if s in children or not latest.with_suffix('.rc').exists():
                    active[s] = dict(log=latest.name,gpu=text.split('gpu=')[-1][:1],progress=text.splitlines()[-1][:160] if text else 'launch')
                    continue
                rc = latest.with_suffix('.rc').read_text().strip()
                if rc and rc!='8':
                    failed[s] = dict(log=latest.name,exit=rc)
                    continue
            waiting.append(s)
        # Check both old E05 inputs in the live worker before starting the other seeds.
        checked = 42 in done or (42 in active and 'start 42 ID GG' in (LOG/active[42]['log']).read_text())
        if not checked:
            waiting = [s for s in waiting if s==42]
        if failed:
            status('incomplete, review required',failed=failed,done=done,active=active)
            return False
        if waiting and not (ROOT/'checks/E04-gate.json').exists():
            try:
                idle = list(free())
            except (OSError,sub.SubprocessError,ValueError):
                idle = []
            for gpu,s in zip(idle,waiting):
                path = LOG/f'E18-{s}-{int(time.time())}.log'
                with path.open('x') as out:
                    children[s]=sub.Popen(['bash',str(HERE/'device.sh'),gpu,'E18',str(s)],
                        cwd=REPO,stdout=out,stderr=sub.STDOUT)
                last[s]=path
                print(now(),s,gpu,path.name,flush=True)
        status('evaluating' if checked else 'E05 replay',done=done,active=active,
               saved=sum(raw('E18',s,sp).exists() for s in SEEDS18 for sp in SPLITS),expected=10)
        time.sleep(10)
    return False


def finish():
    def run(file):
        sub.run([sys.executable,'-B',str(HERE/file),'E18'],cwd=REPO,check=True)
    status('checking results')
    run('analyze.py')
    run('report.py')
    folder = ROOT/'reports/E18'
    verdict = read(folder/'verified.json')['verdict']
    status('verified, independent review and local upload pending',verdict=verdict)
    result = review('E18',[PLAN,HERE/'handoff.py',HERE/'handoff_stats.py',folder/'contrasts.csv',
                          folder/'checks.csv',folder/'verified.json'])
    run('report.py')
    while not stopped():
        if sub.call(['bash',str(HERE/'upload.sh'),'E18'],cwd=REPO)==0:
            run('report.py')
            status('completed',verdict=verdict,saved=10,expected=10,review=result,wandb='verified')
            return
        status('verified, retrying local upload',verdict=verdict,review=result)
        time.sleep(300)


if __name__=='__main__':
    os.umask(0o077)
    with (ROOT/'E18-queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if launch():
                finish()
        except Exception as e:
            traceback.print_exc()
            status('blocked',error=repr(e)[:240])
            raise
