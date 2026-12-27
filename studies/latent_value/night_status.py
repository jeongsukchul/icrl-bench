"""Bounded observer of the registered jobs, without new training or GPU claims."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from paths import I, ROOT, REPO, HERE, read

SEOUL=ZoneInfo('Asia/Seoul')


def tick():
    now=datetime.now(SEOUL)
    sessions=set(subprocess.check_output(['tmux','list-sessions','-F','#S'],text=True).splitlines())
    e04=read(I/'synthesis/ready.json')['E04']
    e18=read(ROOT/'E18-status.json')
    e10=read(ROOT/'status.json')
    ready=read(ROOT/'ready.json')
    completed=e18['stage']=='completed' and e10['E10']=='completed'
    lines=['# December 18 overnight experiments', '',now.strftime('%Y-%m-%d %H:%M KST'), '',
           f"- E04 verification {e04['verified']}/{e04['target']} · [Training progress and expected time](../transfer_interventions_1217/reports/status.md) · [Verification report](../transfer_interventions_1217/synthesis/reports/E04.md)",
           f"- E10 {e10['E10']} · [Queue](status.json)",
           f"- E18 {e18['stage']} · [Per-seed status](E18-status.json)",
           '', '[Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench) · [List of all-episode reports](REPORTS.md)', '']
    for key in ('E18','E10'):
        if key in ready:
            lines.append(f"- [{key} completion report]({ready[key]['file']}) · {ready[key]['completed']}")
    lines+=['']+[r for r in (I/'reports/status.md').read_text().splitlines()
                 if r.startswith(('|Target|Student','|---|---:|---:|---:|','|goal_s44|','|raw_s44|'))]
    temp=ROOT/'night.tmp'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(ROOT/'night.md')
    if (ROOT/'STOP').exists() or (I/'PAUSE').exists():
        return True
    if 'lv1218notify' not in sessions or ('lv1218e10' not in sessions and 'E10' not in ready):
        subprocess.run(['bash',str(HERE/'watch.sh')],cwd=REPO,check=True,timeout=15)
    # The earlier E10 daemon can still write the pre-E18 version of the index.
    if 'E18' in ready and 'reports/E18.md' not in (ROOT/'REPORTS.md').read_text():
        subprocess.run([sys.executable,'-B',str(HERE/'report.py'),'E18'],cwd=REPO,check=True,timeout=90)
    return completed


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--until',required=True,type=datetime.fromisoformat)
    until=parser.parse_args().until
    assert until.tzinfo
    os.umask(0o077)
    with (ROOT/'night.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while datetime.now(SEOUL)<until:
            try:
                if tick():break
            except (OSError,KeyError,ValueError,subprocess.SubprocessError) as err:
                print(datetime.now(SEOUL),repr(err),flush=True)
            time.sleep(60)
