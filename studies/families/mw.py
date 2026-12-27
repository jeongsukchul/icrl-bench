"""ML1 Push transfer pilot. No evaluation success bit or true goal enters the learners."""
from common import *
import multiprocessing as mp
import metaworld
from metaworld.policies import SawyerPushV3Policy
import warnings
from time import perf_counter as clock
W=ROOT/'models/E28'
W.mkdir(exist_ok=True)
K,H=10,500
CENTER=np.array([0.,.85])
UNIT=np.array([.10,.05])
NAME='push-v3'
SEED=2026122428
env=None
def simulate(job):
    global env
    task,split,i,method,seed=job
    if env is None:
        from metaworld.envs.sawyer_push_v3 import SawyerPushEnvV3
        env=SawyerPushEnvV3()
    env.set_task(task)
    if split=='OOD':
        rand=env._last_rand_vec.copy()
        rand[3]=(.11+.04*abs(rand[3])/.10)*np.sign(rand[3])
        assert np.linalg.norm(rand[:2]-rand[3:5])>=.15
        env._last_rand_vec=rand
    policy=SawyerPushV3Policy()
    rng=np.random.default_rng([SEED,i,seed])
    hist=np.zeros((K,12),np.float32)
    goals=[]; returns=[]; success=[]; targets=[]; errors=[]
    if method in ('mean','gaussian','fm'):
        from mw_fit import predict
    started=clock()
    for k in range(K):
        env.seed(SEED+i*100+k)
        o,_=env.reset(seed=SEED+i*100+k)
        assert np.all(o[-3:]==0)
        target=env._target_pos[:2].copy()
        if k: np.testing.assert_allclose(target,targets[0])
        if method=='collect':goal=CENTER+UNIT*rng.uniform(-1,1,size=2)
        elif method=='center':goal=CENTER
        elif method=='oracle':goal=target
        else:
            xy=predict(method,seed,hist,k,o[:7],rng.standard_normal(2))
            goal=CENTER+UNIT*np.clip(xy,-1.6,1.6)
        rewards=np.empty(H); hit=False; puck=np.empty((H,2))
        for t in range(H):
            a=policy.get_action(np.r_[o[:-3],goal,0.02])
            o,rewards[t],end,tr,info=env.step(np.clip(a,-1.,1.))
            assert not end and (not tr or t==H-1) and not np.any(o[-3:])
            hit |= bool(info['success'])
            puck[t]=o[4:6]
        # Only coordinates, the self-chosen hypothesis and observed rewards.
        hist[k]=np.r_[(goal-CENTER)/UNIT,(puck[0]-CENTER)/UNIT,(puck[-1]-CENTER)/UNIT,
                      (puck[rewards.argmax()]-CENTER)/UNIT,rewards.mean(),rewards.max(),
                      rewards[-1],1.]
        returns.append(rewards.sum());success.append(hit);goals.append(goal);targets.append(target)
        errors.append(np.linalg.norm(goal-target))
    return (hist,goals,returns,success,targets,errors,clock()-started)
def bundle(rows):
    return dict(zip(('summary','goals','R','success','targets','error','cpu_elapsed'),map(np.array,zip(*rows))))
def process():
    start=clock()
    benchmark=metaworld.ML1(NAME,seed=SEED)
    assert len(benchmark.test_tasks)==len(benchmark.train_tasks)==50
    workers=22
    def collect(pool,tasks,sp,method,seed):
        st=clock()
        out=W/f'{sp}-{method}-{seed}.npz'
        if not out.exists():
            rows=pool.map(simulate,[(task,sp,i,method,seed) for i,task in enumerate(tasks)],chunksize=1)
            data=bundle(rows)
            write(out,**data,seconds=clock()-st)
        with np.load(out) as data:
            note(sp,method,seed,round(float(data['seconds']),2),data['R'].shape)
            return dict(data)
    with mp.get_context('fork').Pool(workers) as pool:
        train=collect(pool,benchmark.train_tasks,'train','collect',31)
        for sp in SPLITS:
            for name in ('center','oracle'):
                data=collect(pool,benchmark.test_tasks,sp,name,0)
                assert not {tuple(x) for x in train['targets'][:,0]} & {tuple(x) for x in data['targets'][:,0]}
    note('initial data complete',clock()-start)
    import subprocess,sys
    subprocess.run([sys.executable,'-Bu',str(Path(__file__).with_name('mw_fit.py'))],check=True)
    with mp.get_context('fork').Pool(workers) as pool:
        for seed in (42,43,44):
            for sp in SPLITS:
                names=['center','oracle','mean','gaussian','fm']
                data=[collect(pool,benchmark.test_tasks,sp,m,seed if j>=2 else 0) for j,m in enumerate(names)]
                for d in data:np.testing.assert_allclose(d['targets'],data[0]['targets'])
                stack=lambda field:np.stack([x[field] for x in data])
                save('E28',seed,sp,names,stack('R'),success=stack('success'),goal_error=stack('error'),targets=data[0]['targets'],seconds=stack('seconds'))
    write(W/'timing.json',seconds=clock()-start,workers=workers)
if __name__=='__main__':
    warnings.filterwarnings('ignore',category=UserWarning)
    process()
