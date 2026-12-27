"""E91. Goal-conditioned cloning on the archived proposal commands."""
import sys
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax
from flax import linen as nn, serialization

from prefix_spec import (ROOT, REPO, SEEDS, SPLITS, modeldir, out, raw, digest, write, note)
from prefix_run import load_model
from prefix_world import Game, key
from prefix_model import Agent, encode
from belief_push import setup, SawyerPushV3Policy

SPEC = REPO/'research/protocols/20261220_push_control.md'
CHECKS = SPEC.with_name('20261220_push_control_checks.md')
CENTER = np.array([0., .85])
UNIT = np.array([.10, .05])
ES = 2026122461
OLD = ('DPTFull','ASTEROIDFull','PointFull','Gaussian1Full','FM1Full')
DIAG = ('FMStudent','TruthStudent','SawyerFM','SawyerTruth','TruthBC')
NEW = tuple(c+m for c in ('BC','Adapt') for m in ('Point','Gaussian','FM'))


def check():
    assert jax.default_backend() == 'cpu'
    assert digest(SPEC) == digest(out(91)/'registered.md')
    assert digest(CHECKS) == digest(out(91)/'checks.md')
    if any((p/flag).exists() for p in (ROOT, ROOT.parent, REPO) for flag in ('STOP','PAUSE')):
        raise RuntimeError('Study paused')


def features(o,z):
    hand, puck = o[...,:3], o[...,4:7]
    xy = CENTER + UNIT*z
    return np.concatenate([hand, puck, (hand-puck)*10, z,
                           (xy-hand[...,:2])*10],-1).astype('f')


def teacher(o,z):
    """Batched SawyerPushV3Policy for a proposed location, independent of task truth."""
    hand, puck = o[...,:3].astype(float), o[...,4:7].astype(float)
    aim = puck - [.005,0.,0.]
    far = np.linalg.norm(hand[...,:2]-aim[...,:2],axis=-1)>.02
    high = np.abs(hand[...,2]-aim[...,2])>.04
    close = ((np.linalg.norm(hand[...,:2]-puck[...,:2],axis=-1)<=.02)
             & (np.abs(hand[...,2]-puck[...,2])<=.10))
    target = np.concatenate([CENTER+UNIT*z,np.full((*z.shape[:-1],1),.02)],-1)
    desired = np.where(far[...,None],aim+[0,0,.2],
                       np.where(high[...,None],aim+[0,0,.03],target))
    return np.concatenate([10*(desired-hand),.6*close[...,None]],-1).clip(-1,1).astype('f')


def archive(s):
    xx, yy = [], []
    for i in range(45):
        with np.load(modeldir(61,s)/f'data{i}.npz') as f:
            x = f['x']
            z = np.random.default_rng([s,61,i]).uniform(-1,1,(10,2))
            np.testing.assert_allclose(CENTER+UNIT*z[-1], f['proposal'][:2])
            z = np.broadcast_to(z[:,None],(10,500,2))
            u = x[...,36:40]
            np.testing.assert_allclose(teacher(x,z),u,atol=.001,rtol=0)
            xx.append(features(x,z).reshape(-1,13))
            yy.append(u.reshape(-1,4))
    return np.concatenate(xx),np.concatenate(yy)


class Actor(nn.Module):
    @nn.compact
    def __call__(self,x):
        for _ in range(2):
            x = nn.relu(nn.Dense(128)(x))
        return nn.Dense(4)(x)


def act(p,o,z):
    x = features(o,z)
    for i in range(3):
        layer = p['params'][f'Dense_{i}']
        x = x @ layer['kernel'] + layer['bias']
        if i<2:
            x = np.maximum(x,0)
    return x.clip(-1,1)


def rollout(envs,a):
    step = [env.step(u.copy()) for env,u in zip(envs,a)]
    o,r,done,tr,info = zip(*step)
    assert not any(done)
    return np.stack(o),np.array(r),np.array([t['success'] for t in info],bool)


def collect(s,p):
    g = Game(89,s)
    rng = np.random.default_rng([91,s,211])
    envs = [setup(t) for t in g.tasks['train']]
    xx, yy = [], []
    try:
        for ep in range(2):
            z = rng.uniform(-1,1,(45,2))
            o = np.stack([env.reset(seed=s+100*i+ep)[0] for i,env in enumerate(envs)])
            for t in range(500):
                assert not o[:,-3:].any()
                xx.append(features(o,z))
                yy.append(teacher(o,z))
                o,_,_ = rollout(envs,act(p,o,z))
    finally:
        for env in envs:
            env.close()
    return np.concatenate(xx),np.concatenate(yy)


def make_fit(s,model,opt,x,y):
    @jax.jit
    def block(state,bx,by):
        def one(state,data):
            p,st = state
            u,v = data
            loss,grad = jax.value_and_grad(lambda w:j.square(model.apply(w,u)-v).mean())(p)
            upd,st = opt.update(grad,st,p)
            return (optax.apply_updates(p,upd),st),loss
        return jax.lax.scan(one,state,(bx,by))

    def fit(state,first,last,extra=None):
        rows = []
        for step in range(first,last,100):
            check()
            idx = np.random.default_rng([s,91,step]).integers(0,len(x),(100,64))
            bx,by = x[idx],y[idx]
            if extra is not None:
                xx,yy = extra
                jdx = np.random.default_rng([s,92,step]).integers(0,len(xx),(100,32))
                bx = j.concatenate([bx[:,:32],xx[jdx]],1)
                by = j.concatenate([by[:,:32],yy[jdx]],1)
            state,loss = block(state,bx,by)
            err = float(loss.mean())
            assert np.isfinite(err)
            rows.append({'train/updates':step+100,'train/loss':err,
                         'train/fresh_steps':45000 if extra else 0})
        return state,rows

    return fit


def train(s):
    check()
    folder = modeldir(91,s)
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'student.npz'
    start = time.monotonic()
    x,y = map(j.asarray,archive(s))
    model = Actor()
    opt = optax.adam(.001)
    p = model.init(key(s,91),x[:1])
    state = p,opt.init(p)
    fit=make_fit(s,model,opt,x,y)
    shared,rows = fit(state,0,2000)
    (folder/'shared2000.msgpack').write_bytes(serialization.to_bytes(jax.device_get(shared)))
    for name in ('BC','Adapt'):
        extra = None
        if name=='Adapt':
            if not path.exists():
                xx,yy = collect(s,jax.device_get(shared[0]))
                write(path,x=xx,y=yy)
            with np.load(path) as data:
                extra = j.asarray(data['x']),j.asarray(data['y'])
                assert extra[0].shape==(45000,13)
        (p,_),tail = fit(shared,2000,4000,extra)
        p = jax.device_get(p)
        ckpt = folder/(name+'.msgpack')
        ckpt.write_bytes(serialization.to_bytes(p))
        write(ckpt.with_suffix('.json'),sha=digest(ckpt),protocol=digest(SPEC),rows=rows+tail,
              elapsed=time.monotonic()-start,parameters=sum(a.size for a in jax.tree.leaves(p)))
        note(name,s,tail[-1])


def actor(s,name):
    ckpt = modeldir(91,s)/(name+'.msgpack')
    import json
    record = json.loads(ckpt.with_suffix('.json').read_text())
    assert record['sha']==digest(ckpt) and record['protocol']==digest(SPEC)
    return serialization.msgpack_restore(ckpt.read_bytes())


if __name__=='__main__':
    train(int(sys.argv[1]))
