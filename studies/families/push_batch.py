"""Native integration of independent MetaWorld envs. Match public observation and v2 reward."""
from pathlib import Path
import os,ctypes as ct,subprocess
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from prefix_spec import ROOT,out,digest,write
LIB=ROOT/'deps/dec20/push_batch.so'
SRC=Path(__file__).with_suffix('.c')
def norm(x):return np.linalg.norm(x,axis=-1)
def tol(x,l,u,m):
    d=np.maximum(np.maximum(l-x,x-u),0.)
    return 1/(1+(3*d/np.maximum(m,1e-30))**2)
def ham(a,b):return a*b/np.maximum(a+b-a*b,1e-30)
class Batch:
    def __init__(self,envs,o):
        self.envs=envs
        e=envs[0]
        assert e.frame_skip==5 and e.action_scale==.01 and e.reward_function_version=='v2'
        np.testing.assert_array_equal(e.mocap_low,[-.5,.4,.05])
        np.testing.assert_array_equal(e.mocap_high,[.5,1,.5])
        self.n=len(envs)
        self.model=np.array([x.model._address for x in envs],np.uintp)
        self.data=np.array([x.data._address for x in envs],np.uintp)
        self.ix=np.array([e.model.body(v).id for v in ['hand','rightclaw','leftclaw','obj','leftpad','rightpad']]+
              [e.model.geom('objGeom').id,e.model.site('rightEndEffector').id,e.model.site('leftEndEffector').id],'i')
        self.stats=np.zeros((self.n,29))
        self.goal=np.stack([x._target_pos for x in envs])
        self.p0=np.stack([x.obj_init_pos for x in envs])
        self.init=np.stack([x.init_tcp for x in envs])
        self.lo,self.hi=e.sawyer_observation_space.low,e.sawyer_observation_space.high
        self.last=o[:,:18].copy()
        self.integrate=ct.CDLL(str(LIB)).batch
        self.integrate.restype=None
        self.threads=min(6,len(os.sched_getaffinity(0)))
    def step(self,a):
        assert a.shape==(self.n,4) and np.max(np.abs(a))<=1.
        a=np.ascontiguousarray(a,'f')
        delta=np.ascontiguousarray(a[:,:3]*.01,dtype='d')
        b=self.stats
        self.integrate(self.n,*(ct.c_void_p(v.ctypes.data) for v in (self.model,self.data,delta,a,b,self.ix)),self.threads)
        o=np.zeros((self.n,39))
        o[:,:3]=b[:,:3]
        o[:,3]=(norm(b[:,3:6]-b[:,6:9])/.1).clip(0,1)
        obj=o[:,4:7]=b[:,9:12]
        o[:,7:11]=Rotation.from_matrix(b[:,18:27].reshape(-1,3,3)).as_quat()
        o[:,18:36]=self.last
        self.last=o[:,:18].copy()
        o=np.clip(o,self.lo,self.hi)
        tcp=b[:,12:17:2]
        pads=b[:,27:]
        y=tol(abs(pads-obj[:,1:2]),.015,.05,abs(abs(pads-self.p0[:,1:2])-.05))
        xz=tol(norm((tcp-obj)[:,::2]),0,.005,norm((self.p0-self.init)[:,::2])-.005)
        cage=ham(ham(*y.T),xz)
        r=cage+ham(cage,np.where(cage>.97,np.maximum(a[:,3],0),0))
        dist=norm(obj-self.goal)
        place=tol(dist,0,.05,norm(self.p0-self.goal))
        r=np.where((norm(tcp-obj)<.02)&(o[:,3]>0),1+2*r+5*place,r)
        return o,np.where(dist<.05,10.,r),dist<=.05
def test():
    from belief_push import setup,metaworld,SawyerPushV3Policy
    mj=Path(mujoco.__file__).parent
    subprocess.run(['gcc','-shared','-fPIC','-O3','-fopenmp','-I'+str(mj/'include'),str(SRC),
        str(next(mj.glob('libmujoco.so.*'))),'-lm','-Wl,-rpath,'+str(mj),'-o',str(LIB)],check=True)
    tasks=metaworld.ML1('push-v3',seed=2026122461).train_tasks[:3]
    ls,rs=([setup(t) for t in tasks] for _ in range(2))
    expert=SawyerPushV3Policy()
    rng=np.random.default_rng(123)
    err=np.zeros(2)
    hits=0
    for ep in range(2):
        o,ref=[np.stack([e.reset(seed=42+i+ep)[0] for i,e in enumerate(group)]) for group in [ls,rs]]
        np.testing.assert_array_equal(o,ref)
        batch=Batch(ls,o)
        for t in range(500):
            a=np.stack([expert.get_action(np.r_[v[:36],env._target_pos]).clip(-1.,1.) for v,env in zip(o,rs)])
            a[1]=rng.uniform(-1,1,4)
            if t>100:a[2]=0.
            o,r,y=batch.step(a)
            ref,rew,_,_,info=zip(*(e.step(u.copy()) for e,u in zip(rs,a)))
            err=np.maximum(err,[abs(o-ref).max(),abs(r-rew).max()])
            if err[0]>1e-10 or err[1]>2e-6:raise RuntimeError((t,err,o[0,:11],ref[0][:11],r,rew))
            np.testing.assert_array_equal(y,[v['success'] for v in info])
            hits+=int(y.sum())
    assert hits>0
    print(err,hits)
    write(out(115)/'preflight.json',lib=digest(LIB),source=digest(SRC),python=digest(Path(__file__)),maxerr=err.tolist(),steps=3000,hits=hits)
if __name__=='__main__':test()
