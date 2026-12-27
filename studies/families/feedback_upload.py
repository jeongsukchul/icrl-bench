"""Read back local runs while the GPU queue is active."""
import concurrent.futures
import subprocess
import sys
import time
from feedback_spec import ENV, ROOT


def sync(i):
    cmd=[sys.executable,'-Bu','-c',f'from feedback_report import upload; upload({i})']
    with (ROOT/f'logs/E{i}-upload.log').open('a') as log:
        try:
            return subprocess.run(cmd,stdout=log,stderr=log,timeout=300).returncode
        except subprocess.TimeoutExpired:
            return -1


if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        while True:
            active=[i for i in ENV if not (ROOT/f'reports/E{i}.md').exists()]
            if not active: break
            print(time.ctime(),active,list(pool.map(sync,active)))
            time.sleep(25)
