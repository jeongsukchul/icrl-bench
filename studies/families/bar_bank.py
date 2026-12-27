"""Paired intervention bank for a two-attempt controlled SCOUT Push Bar."""
from fixed_trial import REPO,P,ROOT,out,paused,digest,write,read
import os,sys,numpy as np,time,json,fcntl,hashlib
from pathlib import Path
D=out(301)
SC=ROOT/'door/SCOUT'
MW=SC/'third_party/metaworld'
PLAN=REPO/'research/protocols/20261222_push_context.md'
BANK=ROOT/'raw/E301'
SPLITS=('ID','OOD')
LIMIT={'train':512,'ID':256,'OOD':256}
ES={'train':2026600301,'ID':2026610301,'OOD':2026620301}
GRID=np.linspace(-.156,.156,13)
def guard():
    if paused(301):raise SystemExit(8)
    assert digest(PLAN)==digest(D/'registered.md')
def log(msg):
    line=time.strftime('%F %T KST | E301 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def path(sp,i):return BANK/f'{sp}-{i:04d}.npz'
def inputs(sp,i):
    rng=np.random.default_rng(ES[sp]+i)
    z=rng.choice([-1,1])*rng.uniform(.75,1) if sp=='OOD' else rng.uniform(-.75,.75)
    return z,rng.uniform([-.1,.60,-.1],[.1,.70,.1])
def signature():
    fs=[PLAN,Path(__file__),MW/'metaworld/sawyer_xyz_env.py',MW/'metaworld/envs/sawyer_push_test_v2.py',MW/'metaworld/policies/sawyer_push_test_v2_policy.py']
    return {str(f.relative_to(REPO)):digest(f) for f in fs}
def sim(job):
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
    for j,offset in enumerate(GRID):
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
    return dict(seed=ES[sp]+i,z=z,q=q,grid=GRID,action=action,reward=reward,hit=hit,n=n,y=response,version=mujoco.__version__)
def check(sp,i):
    with np.load(path(sp,i)) as d:
        z,q=inputs(sp,i)
        assert d['seed']==ES[sp]+i and d['z']==z and np.array_equal(q,d['q'])
        assert np.array_equal(d['grid'],GRID) and d['y'].shape==(13,4)
        assert (d['n']>0).all() and (d['n']<=500).all()
        assert all(np.isfinite(d[k]).all() for k in ('reward','action','y'))
        assert (d['reward'][np.arange(500)>=d['n'][:,None]]==0).all()
        assert np.array_equal(d['hit'],(d['reward']==10).any(1))
def worker(job):
    sp,i=job
    f=path(sp,i)
    if not f.exists():write(f,**sim(job))
    check(sp,i)
    return f.name,digest(f)
def collect():
    from concurrent.futures import ProcessPoolExecutor
    guard()
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and signature()==read(D/'collection.json')['files']
    BANK.mkdir(exist_ok=True)
    jobs=[(s,i) for s,n in LIMIT.items() for i in range(n)]
    with (D/'collect.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes={}
        with ProcessPoolExecutor(12) as pool:
            for name,h in pool.map(worker,jobs):
                hashes[name]=h
                if len(hashes)%64==0:log(f'physics branch table {len(hashes)}/1024')
        assert set(hashes)==set(f.name for f in BANK.glob('*.npz'))
        write(D/'bank.json',**hashes)
if __name__=='__main__':collect()
