"""Public-history adapter. The instrumented render hook is installed for labels only."""
from door235 import *
from scout.envs.door.suction_sim import GTFlowModel,choose_grasp_points
from unittest.mock import patch
import pybullet as pb
FREQ=np.random.default_rng(235).normal(size=(3,16)).astype('f')*5
O,H,Z=44,44+6+12,12
BASIS=np.vstack([np.zeros(3),np.eye(3)])
def stats(x):
    return np.concatenate([x.mean(0),x.std(0),x.min(0),x.max(0)]).astype('f')
def obs(x):
    v=x.astype('f')@FREQ
    return np.concatenate([stats(x),np.cos(v).mean(0),np.sin(v).mean(0)])
def history(model,P,pcs,actions,flows,**kw):
    n=len(pcs)
    assert n==len(actions)==len(flows) and n<20
    h=np.zeros((19,H),'f')
    for j in range(n):
        h[j]=np.concatenate([obs(pcs[j]),actions[j],stats(flows[j])*10])
    return h,n
class Enough(Exception):pass
class Policy:
    def __init__(self,actor=None,limit=0):
        self.actor=actor
        self.limit=limit
        self.rows=[]
        self.client=None
        self.skipped=0
    def env(self,pm_dir,obj_id,target_link,raw_data,**kw):
        env=self.build(pm_dir,obj_id,target_link,raw_data,**kw)
        er=env.render_env
        self.client=er.client_id
        gt=GTFlowModel(raw_data,env)
        render=env.render
        ix=er.link_name_to_index[target_link]
        def labeled(**kwargs):
            if len(self.rows)>=self.limit:raise Enough
            out=render(**kwargs)
            x,seg=out[4:6]
            mask=seg==ix
            self.y=None
            if mask.any():
                f=gt(out)[mask]
                j=choose_grasp_points(f,x[mask],k=1)[0][0]
                lo,hi=env.get_joint_limits(target_link)
                dz=R.articulate_joint(raw_data,er.get_joint_angles(),target_link,.1*(hi-lo),
                    BASIS,np.full(4,ix),er.link_name_to_index,er.T_world_base)-BASIS
                self.y=(np.r_[x[mask][j],f[j]].astype('f'),dz.flatten().astype('f')*5)
            else:self.skipped+=1
            return out
        env.render=labeled
        return env
    def act(self,model,q,P,**kw):
        x=obs(P)
        if self.limit:
            if self.y is None:raise Enough
            self.rows.append((x,*q,*self.y))
        a=self.actor(x,*q) if self.actor is not None else self.y[0]
        assert a.shape==(6,) and np.isfinite(a).all()
        return None,np.ones(1),a.reshape(1,6),None
    @contextlib.contextmanager
    def install(self):
        with contextlib.ExitStack() as stack:
            self.build=R._make_env
            if self.limit:stack.enter_context(patch.object(R,'_make_env',self.env))
            stack.enter_context(patch.object(R,'predict_target',self.act))
            stack.enter_context(patch.object(R,'adapt_from_history',history))
            try:yield
            except Enough:
                if self.client is not None and pb.isConnected(self.client):pb.disconnect(self.client)
def dataset(s,block):return M/f's{s}-{block}.npz'
def collect(s,block,actor=None):
    file=dataset(s,block)
    if file.exists():return
    rng=np.random.default_rng(s*101+int(block[-1]))
    ids=TRAIN.copy()
    rows=[];keys=[];skipped=0
    for i in range(1024):
        if i%len(ids)==0:rng.shuffle(ids)
        obj=ids[i%len(ids)]
        policy=Policy(actor,min(7 if i<len(ids) else 20,1024-len(rows)))
        with policy.install():run(None,obj,s*100000+int(block[-1])*10000+i)
        rows.extend(policy.rows)
        keys.extend([obj]*len(policy.rows));skipped+=policy.skipped
        if i%20==0:print(time.strftime('%T'),s,block,i,len(rows),skipped,flush=True)
        if len(rows)==1024:break
    assert len(rows)==1024
    data=dict(zip(('x','h','n','a','z'),map(np.stack,zip(*rows))))
    assert all(np.isfinite(x).all() for x in data.values())
    tmp=file.with_suffix('.part.npz')
    np.savez_compressed(tmp,**data,objects=keys,skipped=skipped)
    tmp.replace(file)
    print(time.strftime('%T'),s,block,'labels',len(rows),'objects',len(set(keys)),'skipped',skipped,flush=True)
if __name__=='__main__':
    s=int(sys.argv[1])
    for b in sys.argv[2:]:collect(s,b)
