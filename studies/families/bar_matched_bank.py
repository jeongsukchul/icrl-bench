import bar_bank as base
from bar_bank import *
D=out(306)
OLD=out(301)
PLAN=REPO/'research/protocols/20261222_push_matched.md'
ES={'train':2027010306,'ID':2027020306,'OOD':2027030306}
SIZES={'train':384,'ID':256,'OOD':256}
BANK=ROOT/'raw/E306'
def inputs(sp,i):
    if sp=='train':
        r=np.random.default_rng(ES[sp]+i)
        return r.uniform(-1,1),r.uniform([-.075,.60,-.1],[.075,.70,.1])
    pair=i//2
    r=np.random.default_rng(ES['ID']+2*pair)
    lo=.25+.375*(pair%2)
    z=r.choice([-1,1])*r.uniform(lo,lo+.375,2)[i%2]
    u=r.uniform(-1,1)
    x=.075*u if sp=='ID' else np.sign(u)*(.075+.025*abs(u))
    return z,np.array([x,r.uniform(.6,.7),r.uniform(-.1,.1)])
base.inputs=inputs
base.ES=ES
base.BANK=BANK
def guard():
    if paused(306):raise SystemExit(8)
    base.guard()
    assert digest(PLAN)==digest(D/'registered.md')
def log(msg):
    line=time.strftime('%F %T KST | E306 ')+msg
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
            for name,h in pool.map(one,[(s,i) for s,n in SIZES.items() for i in range(n)]):
                hashes[name]=h
                if len(hashes)%64==0:log(f'continuous-distance physics worlds {len(hashes)}/896')
        assert set(hashes)==set(f.name for f in BANK.glob('*.npz'))
        write(D/'bank.json',**hashes)
if __name__=='__main__':collect()
