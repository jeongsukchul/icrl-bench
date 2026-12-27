"""Privileged geometric reference for navigation feasibility and teacher pretraining."""
import heapq
import math

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.deployment import dark_racecar_io as io
from icrl_bench.envs.f1tenth.dark_racecar import DarkRacecar
from icrl_bench.envs.crax.dark_env import State


def plan(start, points, wheelbase, *, margin=.06, max_expansions=16000):
    """Forward-only Hybrid A* using the same virtual arena and footprint.

    The search model is kinematic. The returned path is evaluated using the
    actual STD simulator, and search work is separately counted.
    """
    ds=.28
    curvature=np.tan(np.array([-.50,-.25,0.,.25,.50]))/wheelbase
    distances=np.linspace(ds/4,ds,4)
    yaw_delta=curvature[:,None]*distances
    denom=np.where(curvature!=0,curvature,1.)[:,None]
    dx=np.where(curvature[:,None]!=0,np.sin(yaw_delta)/denom,distances)
    dy=np.where(curvature[:,None]!=0,(1-np.cos(yaw_delta))/denom,0.)
    goal=points[0]
    hazard=points[1:]

    def index(p):
        return tuple((np.rint(p[:2]/.16).astype(int)).tolist())+(
            int(np.floor((p[2]%(2*np.pi))/(2*np.pi)*32))%32,)

    def heuristic(p):
        return max(0.,np.linalg.norm(p[:2]-goal)-io.GOAL_RADIUS*.65)

    def feasible(poses):
        yaw=poses[...,2]
        c,s=np.cos(yaw),np.sin(yaw)
        delta=hazard-poses[...,:2][...,None,:]
        lx=c[...,None]*delta[...,0]+s[...,None]*delta[...,1]
        ly=-s[...,None]*delta[...,0]+c[...,None]*delta[...,1]
        clearance=np.maximum(np.abs(lx)-io.HALF_LENGTH-margin,0.)**2+np.maximum(np.abs(ly)-io.HALF_WIDTH-margin,0.)**2
        inside=(np.abs(poses[...,0])+np.abs(c)*(io.HALF_LENGTH+margin)+np.abs(s)*(io.HALF_WIDTH+margin)<io.ARENA_HALF_SIZE)&(
            np.abs(poses[...,1])+np.abs(s)*(io.HALF_LENGTH+margin)+np.abs(c)*(io.HALF_WIDTH+margin)<io.ARENA_HALF_SIZE)
        return (inside & np.all(clearance>io.HAZARD_RADIUS**2,axis=-1)).all(-1)

    nodes=[np.asarray(start,np.float64)]
    parent=[-1]
    cost=[0.]
    signature=index(start)
    best={signature:0.}
    queue=[(heuristic(start),0)]
    expanded=0
    finish=None
    while queue and expanded<max_expansions:
        _,i=heapq.heappop(queue)
        p=nodes[i]
        if cost[i]>best.get(index(p),np.inf)+1e-9:
            continue
        expanded+=1
        if np.linalg.norm(p[:2]-goal)<io.GOAL_RADIUS*.65:
            finish=i
            break
        c,s=np.cos(p[2]),np.sin(p[2])
        candidate=np.stack((p[0]+c*dx-s*dy,p[1]+s*dx+c*dy,p[2]+yaw_delta),-1)
        mask=feasible(candidate)
        for action in np.flatnonzero(mask):
            following=candidate[action,-1]
            ident=index(following)
            value=cost[i]+ds+.025*abs(curvature[action])
            if value>=best.get(ident,np.inf):
                continue
            best[ident]=value
            new=len(nodes)
            nodes.append(following)
            parent.append(i)
            cost.append(value)
            heapq.heappush(queue,(value+1.1*heuristic(following),new))
    if finish is None:
        return None,expanded
    path=[]
    while finish>=0:
        path.append(nodes[finish][:2])
        finish=parent[finish]
    return np.asarray(path[::-1],np.float32),expanded


def padded_paths(task,layouts,seeds,maximum=128):
    home=jax.vmap(task.initial_physics)(layouts,seeds)
    pose=np.asarray(home.x)[:,[0,1,4]]
    paths=np.zeros((len(layouts),maximum,2),np.float32)
    length=np.zeros(len(layouts),np.int32)
    expansions=0
    for i,(p,layout) in enumerate(zip(pose,layouts,strict=True)):
        points=np.asarray(task.points(layout))
        path,count=plan(p,points,float(task.nominal.lf+task.nominal.lr))
        expansions+=count
        if path is None or len(path)>maximum:
            paths[i]=p[:2]
            length[i]=1
        else:
            paths[i,:len(path)]=path
            paths[i,len(path):]=path[-1]
            length[i]=len(path)
    return paths,length,expansions


def make_rollout(protocol):
    task=protocol.task
    if not isinstance(task,DarkRacecar):
        raise ValueError("The geometric reference is specific to the car")

    @jax.jit
    def collect(layouts,budgets,seeds,paths,length):
        home,state=protocol.start(layouts,budgets,seeds)
        worlds=len(budgets)
        initial_index=jnp.zeros(worlds,jnp.int32)
        def advance(carry,t):
            state,index=carry
            pose=state.physics.x
            offsets=paths-pose[:,None,:2]
            distance=jnp.linalg.norm(offsets,axis=-1)
            ids=jnp.arange(paths.shape[1])[None]
            # Nondecreasing path index; search a local window to avoid
            # jumping across loops or revisiting completed portions.
            eligible=(ids>=index[:,None])&(ids<=index[:,None]+5)&(ids<length[:,None])
            index=jnp.argmin(jnp.where(eligible,distance,jnp.inf),axis=1)
            target_candidates=(ids>index[:,None])&(ids<length[:,None])&(distance>=.48)
            target_index=jnp.min(jnp.where(target_candidates,ids,length[:,None]-1),axis=1)
            target=paths[jnp.arange(worlds),target_index]-pose[:,:2]
            alpha=jnp.arctan2(target[:,1],target[:,0])-pose[:,4]
            steer=jnp.arctan2(2*(task.nominal.lf+task.nominal.lr)*jnp.sin(alpha),
                               jnp.maximum(jnp.linalg.norm(target,axis=-1),.10))
            speed=.65
            action=jnp.stack((jnp.clip(steer/io.STEER_LIMIT,-1.,1.),
                              jnp.where(length>1,2*speed/io.SPEED_LIMIT-1.,-1.)),-1)
            public=protocol.public(state,budgets)
            state,event=protocol.step(state,home,layouts,budgets,action)
            return (state,index),(public,event)
        (final,_),(public,events)=jax.lax.scan(advance,(state,initial_index),jnp.arange(task.horizon))
        return public,events,final
    return collect
