"""Paired, episode-constant proposals under the E89 public transition interface."""
from push91 import *


def proposal_fn(s,kind):
    fit = load_model(modeldir(89,s)/('Fit'+kind+'Full.msgpack'))
    est = Agent(kind,2,4,True,5000).est
    @jax.jit
    def draw(x,mask,rng):
        mem = encode(fit['estmem'],x)
        noise = jax.random.normal(rng,(len(x),1,2))
        return est.apply(fit['est'],mem,mask,rng,1,noise=noise)[:,0]
    return draw


def student_fn(s):
    pars = load_model(modeldir(89,s)/'FM1Full.msgpack')
    policy = Agent('FM1',2,4,True,5000).policy
    @jax.jit
    def apply(mem,n,q,z):
        return policy.apply(pars['policy'],mem,
                            j.broadcast_to(j.arange(mem.shape[1])<n,mem.shape[:2]),q,z[:,None])
    @jax.jit
    def embed(x):
        return encode(pars['polmem'],x)
    @jax.jit
    def add(mem,i,x):
        return jax.lax.dynamic_update_slice(mem,embed(x)[:,None],(0,i,0))
    return apply,embed,add


def evaluate(s,m,*,custom=None,experiment=91,protocol=SPEC):
    check()
    assert (m in DIAG+NEW or (custom is not None and experiment==112)) and s in SEEDS
    g = Game(89,s)
    assert g.es==ES
    kind = 'Point' if m.endswith('Point') else 'Gaussian' if m.endswith('Gaussian') else 'FM'
    privileged = 'Truth' in m
    student = m.endswith('Student')
    if student:
        apply,_,add = student_fn(s)
    elif not m.startswith('Sawyer'):
        p = custom if custom is not None else actor(s,'Adapt' if m.startswith('Adapt') else 'BC')
    if not privileged:
        draw = proposal_fn(s,kind)
    for sid,sp in enumerate(SPLITS):
        target = raw(experiment,s,m,sp)
        if target.exists():
            continue
        start = time.monotonic()
        world = g.sets[sp]['world']
        assert world.shape[:2]==(50,10)
        assert np.all(world[:,0:1,3:5]==world[:,:,3:5])
        assert (np.abs(world[:,:,3])>.11).all() if sp=='OOD' else (np.abs(world[:,:,3])<=.10).all()
        truth = (world[:,0,3:5]-CENTER)/UNIT
        envs = [setup(t) for t in g.tasks[sp]]
        hist = np.zeros((50,5000,44),'f')
        ret = np.zeros((50,10))
        success = np.zeros_like(ret,bool)
        codes = np.empty((50,10,2))
        if student:
            mem = j.zeros((50,5000,32))
        try:
            for ep in range(10):
                check()
                oo = []
                for i,env in enumerate(envs):
                    env._last_rand_vec = world[i,ep].copy()
                    oo.append(env.reset(seed=ES+100*i+ep)[0])
                    np.testing.assert_allclose(env._target_pos[:2],world[i,ep,3:5],atol=1e-6)
                o = np.stack(oo)
                if privileged:
                    z = truth
                else:
                    rng,_ = jax.random.split(key(ES+sid,ep*500))
                    valid = np.broadcast_to(np.arange(5000)<ep*500,(50,5000))
                    z = np.asarray(draw(hist,valid,rng))
                assert np.isfinite(z).all()
                codes[:,ep] = z
                for t in range(500):
                    idx = ep*500+t
                    assert not o[:,-3:].any()
                    row = hist[:,idx]
                    row[:,:36] = o[:,:36]
                    row[:,36:38] = (ep/10,t/500)
                    if student:
                        a = np.asarray(apply(mem,idx,row[:,:38],z))
                    elif m.startswith('Sawyer'):
                        a = teacher(o,z)
                    else:
                        a = act(p,o,z)
                    assert np.isfinite(a).all() and np.max(np.abs(a))<=1
                    o,r,y = rollout(envs,a)
                    ret[:,ep] += r
                    success[:,ep] |= y
                    row[:,38:42] = a
                    row[:,42] = t==499
                    row[:,43] = r/10
                    if student:
                        mem = add(mem,idx,row)
                note(m,s,sp,ep+1,round(time.monotonic()-start,1),'seconds')
        finally:
            for env in envs:
                env.close()
        for copy in (SEEDS if m=='SawyerTruth' else (s,)):
            write(raw(experiment,copy,m,sp),world=world,reward=ret,success=success,
                  length=np.full((50,10),500),seed=copy,split=sp,method=m,eval_seed=ES,
                  codes=codes,seconds=time.monotonic()-start,protocol=digest(protocol),
                  shared_reference=m=='SawyerTruth')


if __name__=='__main__':
    evaluate(int(sys.argv[1]),sys.argv[2])
