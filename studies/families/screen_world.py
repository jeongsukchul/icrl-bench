"""Public episode summaries for the E72–75 small transfer screens."""
from screen_spec import *
import ctypes as ct
import os,sys,random
from collections import deque
dep=ROOT/'deps/dec20'
sys.path[:0]=[str(dep/'compatible'),str(dep)]
os.environ['MUJOCO_GL']='egl'
def route(grid):
    q=deque([(0,0,[])])
    seen={(0,0)}
    while q:
        x,y,path=q.popleft()
        if (x,y)==(5,5):return path
        for a,(i,j) in enumerate([(1,0),(-1,0),(0,1),(0,-1)]):
            u,v=x+i,y+j
            if 0<=u<6 and 0<=v<6 and grid[u][v]!='H' and (u,v) not in seen:
                seen.add((u,v));q.append((u,v,path+[a]))
    raise ValueError

def tasks(e,sp):
    n=512 if sp=='train' else 64
    rng=np.random.default_rng(es(e)+10000*['train','ID','OOD'].index(sp))
    if e==72:
        from lake import generate_random_map
        # Fixed disjoint maps, shortest path <=16, padding uses a neutral vector.
        accepted={}
        for i in range(50000):
            g=generate_random_map(size=6,seed=es(e)+i)
            p=route(g)
            if len(p)<=16:accepted[tuple(g)]=p
            if len(accepted)==640:break
        lo={'train':0,'ID':512,'OOD':576}[sp]
        maps=list(accepted)[lo:lo+n]
        z=np.zeros((n,16,4),'f')
        for i,m in enumerate(maps):
            p=accepted[m];z[i,np.arange(len(p)),p]=1
        return np.array(maps),z.reshape(n,-1)
    if e==75:
        a=rng.integers(0,3,n)
        y=rng.uniform(-.75,.75,n)
        gain=rng.uniform(*((.68,.86) if sp=='OOD' else (.9,1.1)),size=n)
        return np.stack([a,y,gain],1).astype('f'),np.c_[np.eye(3)[a],y].astype('f')
    theta=rng.uniform(-np.pi,np.pi,(n,e-71))
    r=np.sqrt(rng.uniform(.15**2 if sp=='OOD' else 0,.195**2,theta.shape))
    goals=np.stack([r*np.cos(theta),r*np.sin(theta)],-1).astype('f')
    return goals,goals.reshape(n,-1)/.195

class World:
    def __init__(self,e,sp):
        self.e,self.sp=e,sp
        self.task,self.z=tasks(e,sp)
        self.n,self.d=self.z.shape
        self.k,self.h=TASKS[e][2:]
        rng=np.random.default_rng(es(e)+100*['train','ID','OOD'].index(sp))
        self.starts=rng.uniform(-1,1,(self.n,self.k,2))
        self.f={72:3,73:4,74:6,75:2}[e]
        if e==72:
            import lake
            self.env=lake.MetaFrozenLake(size=6,k_episodes=10,hard_mode=False,recover_mode=False,
                                        slip_chance=.15*(sp=='OOD'),max_episode_steps=36)
        if e in (73,74):
            import dmc_state as dm
            self.env=dm.goalmeta(random=0,environment_kwargs=dict(theta=1,radius=1,dense_reward=False,num_goals=e-71))
            self.env.reset()
            self.run=ct.CDLL(str(dep/'reach.so')).runreach
            self.run.restype=None
            self.checked=False

    def roll(self,idx,k,act):
        n=len(idx)
        cost=np.zeros(n)
        length=np.full(n,self.h)
        if self.e==72:
            env=self.env
            rew=np.zeros(n)
            obs=np.zeros((n,3))
            for b,i in enumerate(idx):
                env.current_map=[list(r) for r in self.task[i]]
                env.current_k=k
                env.soft_reset()
                random.seed(int((self.starts[i,k,0]+1)*1e9))
                actions=act[b].reshape(16,4).argmax(1)+1
                step=0
                for j in range(36):
                    x,y=env.x,env.y
                    a=int(actions[min(step,15)])
                    _,r,_,_,info=env.step(a)
                    if info:
                        obs[b]=[x/5,y/5,a/4]
                        length[b]=j+1;rew[b]=r
                        break
                    step+=int((env.x,env.y)!=(x,y))
            success=rew>0
        elif self.e==75:
            gate,y,gain=self.task[idx].T
            pos=np.c_[np.zeros(n),self.starts[idx,k,0]*(.30 if self.sp=='OOD' else .12)]
            target=np.c_[np.ones(n),np.clip(act[:,3],-.9,.9)]
            passage=np.c_[np.full(n,.5),.6*(act[:,:3].argmax(1)-1)]
            active=np.ones(n,bool);success=np.zeros(n,bool)
            for j in range(75):
                dest=np.where((pos[:,0]<.5)[:,None],passage,target)
                d=dest-pos
                move=np.minimum(1,.055*gain/np.maximum(1e-8,np.linalg.norm(d,axis=1)))
                cross=active&(pos[:,0]<.5)&(move>=1)
                pos[active]+=d[active]*move[active,None]
                pos[cross]=passage[cross]
                crash=cross&(abs(pos[:,1]-.6*(gate-1))>.10)
                hit=active&(np.hypot(pos[:,0]-1,pos[:,1]-y)<.115)
                cost[crash]=1;success|=hit
                length[hit|crash]=j+1;active&=~(hit|crash)
                if not active.any():break
            rew=success.astype(float);obs=pos
        else:
            env=self.env
            goals=self.task[idx].astype('d')
            start=self.starts[idx,k]*[np.pi,np.deg2rad(160)]
            result=np.zeros((n,2+self.d))
            trace=np.empty((300,5))
            arrays=[goals,start,np.ascontiguousarray(act,'d'),result,trace]
            assert all(x.flags.c_contiguous for x in arrays)
            self.run(ct.c_void_p(env.physics.model.ptr._address),n,self.d//2,*[ct.c_void_p(x.ctypes.data) for x in arrays])
            if not self.checked:
                env.set_task(dict(goal_poses=goals[0],goal_radius=.05))
                env.reset()
                with env.physics.reset_context():
                    env.physics.data.qpos[:]=start[0]
                    env.physics.data.qvel[:]=0
                ref=[]
                self.finished=False
                for row in trace:
                    last=env.task._curr_goal_idx==len(goals[0])-1
                    ts=env.step(row[:2])
                    self.finished |= last and np.linalg.norm(ts.observation['state']-goals[0,-1])<.05
                    ref.append([*ts.observation['state'].copy(),ts.reward])
                np.testing.assert_allclose(ref,trace[:,2:],atol=1e-7)
                self.checked=True
            rew,success,obs=result[:,0],result[:,1]>0,result[:,2:]
        summary=np.c_[act,obs,rew/self.h,success,cost,length/self.h].astype('f')
        return summary,rew,success,cost,length
