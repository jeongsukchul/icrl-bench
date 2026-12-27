"""Push-v3 public transitions. The hidden target is used to label actions only."""
from common import ROOT, write
import numpy as np
import warnings
warnings.filterwarnings("ignore",category=UserWarning)
from metaworld.envs.sawyer_push_v3 import SawyerPushEnvV3
from metaworld.policies import SawyerPushV3Policy
import metaworld
from belief_specs import es,base

def setup(task):
    env=SawyerPushEnvV3()
    env.set_task(task)
    return env

def collect(job):
    s,i,task=job
    out=base('E61',s)/f'data{i}.npz'
    if out.exists():return
    env=setup(task)
    rng=np.random.default_rng([s,61,i])
    expert=SawyerPushV3Policy()
    frames=np.zeros((10,500,41),'f')
    targets=np.zeros((10,500,4),'f')
    for k in range(10):
        o,_=env.reset(seed=s+100*i+k)
        goal=env._target_pos.copy()
        assert not o[-3:].any()
        proposal=np.r_[[0.,.85]+rng.uniform(-1,1,2)*[.10,.05],.02]
        for t in range(500):
            cmd=expert.get_action(np.r_[o[:-3],proposal]).clip(-1.,1.)
            targets[k,t]=expert.get_action(np.r_[o[:-3],goal]).clip(-1.,1.)
            frames[k,t,:36]=o[:-3]
            frames[k,t,36:40]=cmd
            o,r,done,tr,_=env.step(cmd)
            assert not done and not o[-3:].any()
            frames[k,t,-1]=r/10
    env.close()
    write(out,x=frames,y=targets,goal=(goal[:2]-[0.,.85])/[.1,.05],proposal=proposal)
    print('collected',s,i,flush=True)

if __name__=='__main__':
    import multiprocessing as mp
    tasks=metaworld.ML1('push-v3',seed=es('E61')).train_tasks
    assert len(tasks)==50
    for s in range(42,45):base('E61',s).mkdir(exist_ok=True)
    with mp.get_context('fork').Pool(8) as pool:
        list(pool.imap_unordered(collect,[(s,i,t) for s in range(42,45) for i,t in enumerate(tasks)]))
