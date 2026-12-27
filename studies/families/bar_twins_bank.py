import bar_bank as base
from bar_bank import *
D=out(304)
OLD=out(301)
PLAN=REPO/'research/protocols/20261222_push_twins.md'
ES={'ID':2026810304,'OOD':2026820304}
BANK=ROOT/'raw/E304'
def inputs(sp,i):
    rand=np.random.default_rng(ES[sp]+i-i%2)
    size=rand.uniform(.75,1) if sp=='OOD' else rand.uniform(0,.75)
    return size*(2*(i%2)-1),rand.uniform([-.1,.60,-.1],[.1,.70,.1])
base.inputs=inputs
base.ES=ES
base.BANK=BANK
def guard():
    if paused(304):raise SystemExit(8)
    base.guard()
    assert digest(PLAN)==digest(D/'registered.md')
def log(msg):
    line=time.strftime('%F %T KST | E304 ')+msg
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
                if len(hashes)%64==0:log(f'left-right paired worlds {len(hashes)}/512')
        assert set(hashes)==set(f.name for f in BANK.glob('*.npz'))
        write(D/'bank.json',**hashes)
if __name__=='__main__':collect()
