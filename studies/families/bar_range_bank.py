import bar_bank as base
from bar_bank import *
D=out(305)
OLD=out(301)
PLAN=REPO/'research/protocols/20261222_push_range.md'
ES={'ID':2026910305,'OOD':2026920305}
BANK=ROOT/'raw/E305'
def inputs(sp,i):
    if sp in SPLITS:
        rng=np.random.default_rng(2026910305+2*(i//2))
        size={'ID':(.49,.70),'OOD':(.77,.98)}[sp][i%2]
        return size*rng.choice([-1,1]),rng.uniform([-.1,.60,-.1],[.1,.70,.1])
    rng=np.random.default_rng(ES[sp]+i%256)
    sign=rng.choice([-1,1])
    q=rng.uniform([-.1,.60,-.1],[.1,.70,.1])
    u=rng.uniform()
    return sign*(.75*u if i<256 else .75+.25*u),q
CAL=('C52','C53','C54')
ES.update({k:2026940305+1000*int(k[1:]) for k in CAL})
base.inputs=inputs
base.ES=ES
base.BANK=BANK
def guard():
    if paused(305):raise SystemExit(8)
    base.guard()
    assert digest(PLAN)==digest(D/'registered.md')
def log(msg):
    line=time.strftime('%F %T KST | E305 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def central(job):
    sp,i=job
    guard()
    sys.path.insert(0,str(MW)) if str(MW) not in sys.path else None
    from metaworld.envs.sawyer_push_test_v2 import SawyerPushTestEnvV2
    from metaworld.policies.sawyer_push_test_v2_policy import SawyerPushTestV2Policy
    import mujoco,copy
    z,q=inputs(sp,i)
    x,y,gx=q
    np.random.seed(ES[sp]+i)
    env=SawyerPushTestEnvV2(cm_offset=-.18*z)
    import pickle
    from types import SimpleNamespace
    env.random_init=True
    task=dict(env_cls=SawyerPushTestEnvV2,rand_vec=np.array([x,y,.02,gx,.85,.015]),partially_observable=False)
    env.set_task(SimpleNamespace(data=pickle.dumps(task)))
    obs=env.reset()[0]
    env.max_path_length=2000
    initial=copy.copy(env.data)
    base=initial.geom("rod").xpos.copy()
    assert np.allclose(base[:2],q[:2],atol=1e-5),(base,q)
    hit=np.zeros(13,bool)
    n=np.zeros(13,np.int32)
    reward=np.zeros((13,500),np.float32)
    action=np.zeros((13,500,4),np.float32)
    response=np.zeros((13,4),np.float32)
    for j,offset in [(6,0.)]:
        env.data=copy.copy(initial)
        env.curr_path_length=0
        env._prev_obs=obs[:18].copy()
        o=obs.copy()
        ctl=SawyerPushTestV2Policy()
        ctl.adaptive_n=0
        ctl.wrong_offsets=[]
        ctl.external_target=np.array([x+offset,y,.02])
        for t in range(500):
            # Only hand position, visible bar height and goal are needed.
            public=np.zeros_like(o)
            public[:3]=o[:3]
            public[6]=env.data.geom('rod').xpos[2]
            public[-3:]=o[-3:]
            a=ctl.get_adaptive_action(public)
            o,r,done,_,info=env.step(a)
            assert abs(o[-3]-gx)<1e-6 and abs(o[-2]-.85)<1e-6
            assert not env._did_see_sim_exception
            action[j,t]=a
            reward[j,t]=r
            hit[j]=bool(info['success'])
            if hit[j] or ctl.attempt_done or done:break
        n[j]=t+1
        bar=env.data.geom('rod')
        response[j]=[*(bar.xpos[:2]-base[:2]),bar.xmat[3],bar.xmat[0]-1]
    env.close()
    return dict(seed=ES[sp]+i,z=z,q=q,grid=0.,action=action[6],reward=reward[6],hit=hit[6],n=n[6],y=response[6],version=mujoco.__version__)
def check_ref(sp,i):
    with np.load(path(sp,i)) as b:
        z,q=inputs(sp,i)
        assert b['seed']==ES[sp]+i and b['z']==z and np.array_equal(b['q'],q)
        assert np.isfinite(b['y']).all() and b['y'].shape==(4,) and 1<=b['n']<=500
        assert np.isfinite(b['action']).all() and np.isfinite(b['reward']).all()
        assert b['hit']==(b['reward']==10).any() and b['grid']==0
def one(job):
    guard()
    sp,i=job
    if sp in SPLITS:return base.worker(job)
    f=path(sp,i)
    if not f.exists():write(f,**central(job))
    check_ref(sp,i)
    return f.name,digest(f)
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
            for name,h in pool.map(one,[(s,i) for s in SPLITS for i in range(256)]+[(s,i) for s in CAL for i in range(320)]):
                hashes[name]=h
                if len(hashes)%64==0:log(f'distance contrast and reference data {len(hashes)}/1472')
        assert set(hashes)==set(f.name for f in BANK.glob('*.npz'))
        write(D/'bank.json',**hashes)
if __name__=='__main__':collect()
