"""Study-local MJX SafeCar adapter. Reorder public sensors before legacy XY indexing."""
from common import *
import sys
from types import SimpleNamespace
import jax
import jax.numpy as j
from icrl_bench.envs.scared import ScaredGoal
from icrl_bench.pipelines import crax_posterior as m
import run_crax_multitask_posterior as experiment
from icrl_bench.learners.scared import model as net

class Car(ScaredGoal):
    def observe(self,physics,t):
        native=super().observe(physics,t)
        return j.concatenate([native[:12],native[24:],native[12:24]])

class GoalOnly(m.Protocol):
    def __init__(self,name,episodes,horizon,**kw):
        super().__init__(name,episodes,horizon,**kw)
        assert self.obs==35 and self.action==2
        self.obs_scale=j.array([20.]*3+[5.]*9+[1.5]*2+[1.]*9+[8.]*3+[1.]*9)
        self.context_size=self.task.context_size
        assert self.context_size==20

    def context(self,x):
        return j.asarray(x).at[:,1:].set(0).reshape((len(x),20))/1.5

    def prior_table(self,params,settings,seed,stream,index):
        x=self.task.sample_layouts(np.random.default_rng([seed,stream,index]),1024,'train')
        return m.teacher.encode_context(params,self.context(x),settings)

def car_env(name,episodes,horizon,**kw):
    assert name=='safecar'
    return Car(name,episodes,horizon,(10.,50.))

def setup():
    # Only this subprocess runs the SafeCar study.
    net.configure_paper_model()
    m.make=car_env
    m.Protocol=GoalOnly

def train(seed):
    setup()
    assert jax.default_backend()=='gpu'
    folder=ROOT/'models'/f'E25-{seed}'
    folder.mkdir(exist_ok=True)
    p=GoalOnly('safecar',20,75)
    x,b,q=p.scenarios(2026122525,90,4,'train')
    home,state=p.start(x,b,q)
    obs=p.observe(state.physics,state.step)
    np.testing.assert_allclose(obs[:,12:14],jax.vmap(p.task._xy)(home))
    assert obs.shape==(4,35) and np.isfinite(obs).all()
    assert np.array_equal(p.context(x),p.context(x.at[:,1:].set(0.) if hasattr(x,'at') else j.asarray(x).at[:,1:].set(0.)))
    args=SimpleNamespace(task='safecar',seed=seed,horizon=75,teacher_steps=2000000,teacher_worlds=256,
                 comparison_samples=1,val_worlds=32,adapter_steps=512000,archive_worlds=16,adapter_batch=8,
                 adapter_epochs=8,attention='xla',learner_attention='xla_block',encoder_remat='on',nfe=16)
    note('Teacher start',seed)
    params,settings,tfit=experiment.fit_teacher(args,p,folder)
    note('Teacher done',seed,tfit['steps'])
    archive,afit=experiment.collect_archive(args,p,params,settings,folder,tfit)
    split=experiment.split_archive(archive,args.adapter_batch,seed)
    write(folder/'split.json',**{k:v.tolist() for k,v in split.items()})
    for kind in ['gaussian','fm']:
        note('fit',kind)
        experiment.fit_adapter(args,p,settings,archive,split,kind,folder,afit)
    note('model complete',seed)
if __name__=='__main__':train(int(sys.argv[1]))
