from fixed_sync import *
from main_dispatch import inventory
from main_review_watch import log
import concurrent.futures
def route(m,gpu):
    if paused(244):raise SystemExit(8)
    log(f'E244 technical recovery · same replay path {m} A6000-{gpu}')
    sub.run(remote(f'bash studies/families/fixed_route.sh {gpu} {m} 244'),check=True)
    pull(244,m)
    from fixed_report import validate
    c=guard(244)
    validate(244,c,m)
    for q in pairs(c):
        with np.load(path(244,m,*q)) as z:
            assert z['technical_retry']==1 and z['runner']==digest(P/'fixed_route.py') and z['capture_error']<1e-5
    log(f'E244 {m} same-path verification complete')
if __name__=='__main__':
    todo=list(ARMS)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        busy={}
        while todo or busy:
            if paused(244):raise SystemExit(8)
            for g,f in list(busy.items()):
                if f.done():f.result();del busy[g]
            for g in inventory('A6000'):
                if todo and g not in busy:busy[g]=pool.submit(route,todo.pop(0),g)
            time.sleep(5)
    sub.run([sys.executable,'-Bu',str(P/'fixed_report.py'),'244'],check=True)
