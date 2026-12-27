import bar_bank as base
from bar_bank import *
D=out(303)
OLD=out(301)
PLAN=REPO/'research/protocols/20261222_push_transfer.md'
ES={'ID':2026710303,'OOD':2026720303}
BANK=ROOT/'raw/E303'
base.ES=ES
base.BANK=BANK
def guard():
    if paused(303):raise SystemExit(8)
    base.guard()
    assert digest(PLAN)==digest(D/'registered.md')
def log(msg):
    line=time.strftime('%F %T KST | E303 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def one(job):
    guard()
    return base.worker(job)
def collect():
    from concurrent.futures import ProcessPoolExecutor
    guard()
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and signature()==read(OLD/'collection.json')['files']
    assert read(D/'collection.json')==dict(source=digest(Path(__file__)),protocol=digest(PLAN),seeds=ES)
    BANK.mkdir(exist_ok=True)
    with (D/'collect.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes={}
        with ProcessPoolExecutor(12) as pool:
            for name,h in pool.map(one,[(s,i) for s in SPLITS for i in range(256)]):
                hashes[name]=h
                if len(hashes)%64==0:log(f'independent physics worlds {len(hashes)}/512')
        assert set(hashes)==set(f.name for f in BANK.glob('*.npz'))
        write(D/'bank.json',**hashes)
if __name__=='__main__':collect()
