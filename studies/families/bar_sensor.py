"""Collect public intermediate observations and reproduce old central pushes."""
from bar_bank import MW, GRID
from fixed_trial import ROOT, out, paused, digest, write, read
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, numpy as np

def sim(q,z,seed,central=False):
    if paused(367):raise SystemExit(8)
    sys.path.insert(0,str(MW)) if str(MW) not in sys.path else None
    from metaworld.envs.sawyer_push_test_v2 import SawyerPushTestEnvV2
    from metaworld.policies.sawyer_push_test_v2_policy import SawyerPushTestV2Policy
    import mujoco,copy
    x,y,gx=q
    np.random.seed(seed)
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
    sensor=np.zeros((500,5))
    for j,offset in enumerate(GRID):
        if central and j!=6:continue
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
            if j==6:
                qx,qy,qz,qw=o[7:11]
                sensor[t,:3]=o[:3]
                sensor[t,3:]=[2*(qx*qy+qw*qz),-2*(qy*qy+qz*qz)]
            action[j,t]=a
            reward[j,t]=r
            hit[j]=bool(info['success'])
            if hit[j] or ctl.attempt_done or done:break
        n[j]=t+1
        bar=env.data.geom('rod')
        response[j]=[*(bar.xpos[:2]-base[:2]),bar.xmat[3],bar.xmat[0]-1]
    env.close()
    np.testing.assert_allclose(sensor[n[6]-1,3:],response[6,2:],atol=1e-6)
    return dict(sensor=sensor,seed=seed,z=z,q=q,grid=GRID,action=action,reward=reward,hit=hit,n=n,y=response,version=mujoco.__version__)

def replay(job):
    e,sp,i,sha=job
    path=ROOT/'raw'/f'E{e}'/f'{sp}-{i:04d}.npz'
    assert digest(path)==sha
    with np.load(path) as old:
        d=sim(old['q'],old['z'].item(),old['seed'].item(),True)
        for key in ('action','n','reward','hit','y'):
            np.testing.assert_array_equal(old[key][6],d[key][6],err_msg=str(path)+key)
        return d['sensor']

def recover(e,sp,n,folder):
    target=folder/f'E{e}-{sp}.npz'
    hashes=read(out(e)/'bank.json')
    jobs=[(e,sp,i,hashes[f'{sp}-{i:04d}.npz']) for i in range(n)]
    if not target.exists():
        with ProcessPoolExecutor(24) as pool:
            sensor=np.stack(list(pool.map(replay,jobs,chunksize=4)))
        write(target,sensor=sensor,sha=np.array([t[-1] for t in jobs]))
    with np.load(target) as d:
        assert d['sensor'].shape==(n,500,5) and np.isfinite(d['sensor']).all()
        assert d['sha'].tolist()==[t[-1] for t in jobs]
    print(e,sp,n,digest(target),flush=True)

if __name__=='__main__':
    folder=Path(sys.argv[1])
    for job in ((363,'ID',256),(364,'ID',512),(365,'ID',1024),(365,'OOD',1024)):
        recover(*job,folder)
