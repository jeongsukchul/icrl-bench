"""E144. Frozen controller, public crossing evidence and exact interval sampling."""
import json
import sys
import numpy as np
from history_prior import (METHODS as OLD, DIRECT, REPO, SEEDS, SPLITS, test,
                           digest, verify, modeldir, note, out, path_for, raw, write)

PLAN = REPO/'research/protocols/20261220_route_elimination.md'
NEW = ('Uniform','GateOnly','YOnly','PosteriorWrite','PosteriorAll','Truth')
METHODS = (*NEW,*OLD)
REPLAY = tuple(m for m in OLD if m not in DIRECT)


def source(i,s,m,sp):
    path = path_for(i,s,m,sp)
    assert digest(path) == json.loads((out(i)/'check.json').read_text())['sha256'][path.name]
    return path


def infer(past,valid,u,*,intervals=False):
    """Inverse CDF of the product posterior. No model weights or task input."""
    import jax
    import jax.numpy as j
    x,y,c = (past[...,i] for i in (-5,-4,-3))
    cross = valid & (past[...,0] < .5) & (x == .5)
    band = j.abs(y[...,None] - j.array([-.6,0.,.6])) <= .10
    allowed = ~j.any(cross[...,None] & (band == (c[...,None] > 0)),1)
    idx = j.sum(j.cumsum(allowed,1) <= (u[:,0]*allowed.sum(1))[:,None],1)
    hit = valid & (past[...,-1] > 0)
    dy = j.sqrt(j.maximum(0.,.115**2 - (x-1.)**2))
    lo = j.maximum(-.75,j.where(hit,y-dy,-1.).max(1,keepdims=True))
    hi = j.minimum(.75,j.where(hit,y+dy,1.).min(1,keepdims=True))
    miss = valid & ~hit & (dy > 0)
    ends = [j.clip(j.where(miss,y+sign*dy,lo),lo,hi) for sign in (-1,1)]
    left,right = jax.lax.sort_key_val(*ends,dimension=1)
    start = j.concatenate((lo,jax.lax.cummax(right,axis=1)),1)
    gap = j.maximum(0.,j.concatenate((left,hi),1)-start)
    cdf = j.cumsum(gap,1)
    total = cdf[:,-1]
    v = j.minimum(u[:,1]*total,j.nextafter(total,j.zeros_like(total)))
    ix = (j.arange(len(x)),j.argmax(cdf>v[:,None],1))
    draw = start[ix]+j.clip(v-cdf[ix]+gap[ix],0.,gap[ix])
    if intervals:
        return idx,draw,total,allowed,start,gap
    return idx,draw,total,allowed


class Evidence:
    def apply(self,tape,data,mode,key):
        import jax
        import jax.numpy as j
        past,valid,value,known = data
        u = jax.random.uniform(key,(len(past),2))
        gate,y,total,allowed = infer(past,valid,u)
        g = j.where((mode==1)|(mode==3)|(mode==4),gate,(u[:,0]*3).astype(int))
        z = j.where((mode>=2)&(mode<=4),y,u[:,1]*1.5-.75)
        code = j.concatenate([jax.nn.one_hot(g,3),z[:,None]],1)
        code = j.where(known & ((mode!=4)|(j.arange(4)<3)),value,code)
        # Replays and privileged control alone receive nonzero tapes.
        ep = j.sum(valid & (past[...,-2]>0),1)
        code = j.where(mode>=5,tape[j.arange(len(past)),ep],code)
        ok = (total>0)&allowed.any(1)
        return j.where(ok[:,None],code,j.nan)


def audit(xy,length,r,c,world,z,m):
    """Independent NumPy check of all valid transitions and predecision exclusions."""
    n,k,h = xy.shape[:3]
    true = world[:,0].astype(int)
    possible = np.ones((n,3),bool)
    stats = np.zeros((n,k,7),bool)
    alive = np.arange(h)<length[...,None]
    hit = (np.arange(h)==length[...,None]-1)&(r[...,None]>0)
    goal = world[:,1,None,None]
    dist = np.hypot(xy[...,0]-1.,xy[...,1]-goal)
    assert np.all((~alive)|((dist<.115)==hit)|(np.abs(dist-.115)<2.e-6))
    row = np.arange(n)
    seen = np.zeros(n,bool)
    reached = np.zeros(n)
    for i in range(k):
        gate = z[:,i,:3].argmax(1)
        y = z[:,i,3]
        assert possible[row,true].all()
        ng = possible.sum(1)
        prev = xy[:,:i]
        dx = prev[...,0]-1.
        py = prev[...,1]
        near = alive[:,:i] & (np.abs(dx)<.115)
        neg = near & ~hit[:,:i]
        within = (dx**2+(py-y[:,None,None])**2 < .115**2)
        bad = (within & neg).any((1,2))
        outside = np.abs(y)>.75
        intersects = neg & (dx**2+np.maximum(np.abs(py)-.75,0.)**2 < .115**2)
        eligible = ~seen & (i>0)
        # gate inferred by two negatives is still unconfirmed by safe passage
        passed = (xy[:,:i,:,0]==.5).any(-1)&(c[:,:i]==0)
        gate_opp = eligible & ~passed.any(1) & (ng<3)
        y_opp = eligible & intersects.any((1,2))
        stats[:,i] = np.stack([eligible,gate_opp,~possible[row,gate],y_opp,bad & ~outside,outside,seen],1)
        if m in NEW:
            if m in ('GateOnly','PosteriorWrite','PosteriorAll','Truth'):
                assert possible[row,gate].all()
            if m in ('YOnly','PosteriorWrite','PosteriorAll','Truth'):
                verify_y = ~seen if m in ('YOnly','PosteriorWrite') else np.ones(n,bool)
                assert not (outside & verify_y).any()
                distance = np.hypot(dx,py-y[:,None,None])
                assert not (verify_y[:,None,None] & neg & (distance<.115-2e-6)).any()
                if m in ('PosteriorAll','Truth'):
                    assert not (hit[:,:i] & (distance>.115+2e-6)).any()
            if m not in ('PosteriorAll','Truth'):
                np.testing.assert_array_equal(y[seen],reached[seen])
        crossing = (xy[:,i,:,0]==.5)&alive[:,i]
        valid = crossing.any(1)
        at = xy[row,i,crossing.argmax(1),1]
        band = np.abs(at[:,None]-np.array([-.6,0.,.6],np.float32))<=.10
        np.testing.assert_array_equal(valid & ~band[row,true],c[:,i])
        possible &= ~valid[:,None] | (band != (c[:,i,None]>0))
        assert possible[row,true].all()
        got = r[:,i]>0
        reached = np.where(got & ~seen,xy[row,i,length[:,i]-1,1],reached)
        seen |= got
    return stats


def run(s):
    import jax
    from control_run import params,Game
    from partial_agent import Roll
    from reward_transfer import route
    assert s in SEEDS and verify(141)==137 and digest(PLAN)==digest(out(144)/'registered.md')
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g = Game(81,s)
    runner = g.make_roll(Roll(g,Evidence(),14),False)
    actor = params(93,s,'Adapt')
    actor_sha = digest(modeldir(93,s)/'Adapt.msgpack')
    for sid,sp in enumerate(SPLITS):
        w = g.sets[sp] = route(test(137),sp)
        world = w['world']
        tape0 = np.zeros((256,20,4),'f')
        for m in (*NEW,*REPLAY):
            verify(141)
            path = raw(144,s,m,sp)
            if path.exists():
                with np.load(path) as f:
                    assert f['protocol']==digest(PLAN) and f['actor_sha']==actor_sha
                continue
            tape = tape0
            mode = NEW.index(m) if m in NEW else 6
            if m=='Truth':
                tape = tape0.copy()
                tape[np.arange(256),:,world[:,0].astype(int)] = 1
                tape[:,:,3] = world[:,1,None]
            if m in REPLAY:
                with np.load(source(141,s,m,sp)) as f:
                    tape = f['executed']
                    if m.startswith('Prior'):assert f['actor_sha']==actor_sha
            p = dict(actor=actor,est=tape,goal=0.)
            r,c,b,l,pair,x = runner(p,sp,np.arange(256),20,mode,test(137)+sid)
            z = pair[:,:,4:]
            assert np.isfinite(pair).all()
            if m in REPLAY:
                with np.load(source(141,s,m,sp)) as f:
                    for field,v in [('reward',r),('cost',c),('length',l),('executed',z)]:
                        np.testing.assert_array_equal(v,f[field],err_msg=f'{s} {sp} {m} {field}')
            if 0<mode<5:
                with np.load(raw(144,s,'Uniform',sp)) as f:
                    for field,v in [('reward',r),('cost',c),('length',l),('executed',z)]:
                        np.testing.assert_allclose(v[:,0],f[field][:,0],atol=2e-6)
            xy = x[...,-5:-3]
            stats = audit(xy,l,r,c,world,z,m)
            write(path,seed=s,method=m,eval_seed=test(137),split=sp,protocol=digest(PLAN),actor_sha=actor_sha,
                  reward=r,cost=c,length=l,success=b,budget=np.zeros(256),executed=z,flags=stats,
                  xy=xy,step_reward=x[...,-1],step_cost=x[...,-3],**w)
            note(144,s,sp,m,'verified')


if __name__=='__main__':
    run(int(sys.argv[1]))
