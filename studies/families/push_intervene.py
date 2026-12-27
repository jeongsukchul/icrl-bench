"""E115. Public phase interventions and three independent ASTEROID-style retrainings."""
import os
os.environ['OMP_WAIT_POLICY']='PASSIVE'
from control_checks import *
from prefix_run import Agent,load_model,save_model,Game,key,Memory,encode,batch_at,optax,jax,j
from push91 import actor,act,setup,ES,CENTER,UNIT
from push_batch import Batch,LIB,SRC

def phase(o):
    hand,puck=o[...,:3],o[...,4:7]
    far=np.linalg.norm(hand[...,:2]-puck[...,:2]+[.005,0],axis=-1)>.02
    return np.where(far,0,np.where(abs(hand[...,2]-puck[...,2])>.04,1,2))
def command(o,goal,ph):
    hand,puck=o[:,:3],o[:,4:7]
    close=(np.linalg.norm(hand[:,:2]-puck[:,:2],axis=-1)<=.02)&(abs(hand[:,2]-puck[:,2])<=.1)
    desired=np.where((ph==2)[:,None],goal,puck+np.stack([np.full(len(o),-.005),np.zeros(len(o)),np.where(ph==0,.2,.03)],1))
    return np.c_[10*(desired-hand),close*.6].clip(-1.,1.).astype('f')
def query(q,m):
    return j.concatenate((q,10*(q[...,:3]-q[...,4:7])),axis=-1) if m=='Relative' else q
def runner(g,m,ag):
    controller=actor(g.s,'BC') if m=='Hierarchy' else None
    @jax.jit
    def predict(p,state,q):
        return ag.act(p,state,query(q,m),key(0,0),0,0)[0]
    @jax.jit
    def update(p,state,x):
        return ag.update(p,state,0,x,j.ones(len(x),bool),j.zeros(len(x),bool),state[3:5])
    def rollout(p,sp,ix,k):
        train=sp=='train'
        n=len(ix)
        envs=[setup(g.tasks[sp][i]) for i in ix]
        state=ag.init(n)
        if train:
            x=np.zeros((n,5000,44),'f')
            y=np.zeros((n,5000,ag.policy.actions),'f')
        stats={name:np.zeros((n,k)) for name in ('reward','success','ready','share','switches','aligned')}
        try:
            for ep in range(k):
                validate(115)
                if not train:
                    for env,i in zip(envs,ix):env._last_rand_vec=g.sets[sp]['world'][i,ep].copy()
                o=np.stack([env.reset(seed=int((g.s if train else ES)+100*i+ep))[0] for env,i in zip(envs,ix)])
                assert not o[:,-3:].any()
                sim=Batch(envs,o)
                if train:np.testing.assert_allclose(sim.goal[:,:2],CENTER+g.push_z[ix]*UNIT,atol=1e-6)
                else:np.testing.assert_allclose(sim.goal[:,:2],g.sets[sp]['world'][ix,ep,3:5],atol=1e-6)
                previous=None
                q=np.zeros((n,38),'f')
                q[:,36]=ep/10
                for t in range(500):
                    idx=ep*500+t
                    q[:,:36]=o[:,:36]
                    q[:,37]=t/500
                    ph=phase(o)
                    stats['ready'][:,ep]=np.maximum(stats['ready'][:,ep],ph==2)
                    stats['aligned'][:,ep]=np.maximum(stats['aligned'][:,ep],ph>0)
                    if train:
                        label=command(o,sim.goal,ph)
                        y[:,idx]=g.push_z[ix] if m=='Hierarchy' else label
                    if train and k==1:
                        a=label
                    else:
                        pred=np.asarray(predict(p,state,q))
                        a=act(controller,o,pred) if controller is not None else pred
                        if m in PUSH[:3]:
                            use={'ExpertApproach':ph!=2,'ExpertPush':ph==2,'ExpertLower':ph==1}[m]
                            goal=sim.goal if m=='ExpertPush' else np.zeros_like(sim.goal)
                            a=np.where(use[:,None],command(o,goal,ph),a)
                            stats['share'][:,ep]+=use/500.
                            if previous is not None:stats['switches'][:,ep]+=previous!=use
                            previous=use
                    o,r,hit=sim.step(a)
                    stats['reward'][:,ep]+=r
                    stats['success'][:,ep]=np.maximum(stats['success'][:,ep],hit)
                    token=np.c_[q,a,np.full(n,t==499),r/10].astype('f')
                    if train:x[:,idx]=token
                    if not train or k>1:state=update(p,state,token)
                note(m,g.s,sp,k,ep+1,stats['success'][:,ep].mean(),stats['ready'][:,ep].mean())
        finally:
            for env in envs:env.close()
        stats['success']=stats['success'].astype(bool)
        return (x,y) if train else stats
    return rollout

def fit(g,m,ag,roll):
    s=g.s
    path=modeldir(115,s)/(m+'.msgpack')
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.with_suffix('.json').exists():return load_model(path,PLAN)
    start=time.monotonic()
    w=Memory().init(key(s,71),j.zeros((64,8,44)))
    def empty(n):return j.zeros((n,0,1))
    net=ag.policy.init(key(s,72),j.zeros((64,8,32)),j.ones((64,8),bool),query(j.zeros((64,38)),m),empty(64))
    p=dict(polmem=w,policy=net)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    def loss(p,x,mask,q,y):
        a=ag.policy.apply(p['policy'],encode(p['polmem'],x),mask,query(q,m),empty(len(q)))
        return j.square(a-y).mean()
    @jax.jit
    def block(state,xx,yy,idx):
        def step(state,ind):
            p,st=state
            i,t=ind[:,0],ind[:,1]
            times=t[:,None]+j.arange(-5000,0)
            valid=times>=0
            hist=j.where(valid[:,:,None],xx[i[:,None],times.clip(0)],0)
            val,grad=jax.value_and_grad(loss)(p,hist,valid,xx[i,t,:38],yy[i,t])
            u,st=opt.update(grad,st,p)
            return (optax.apply_updates(p,u),st),val
        return jax.lax.scan(step,state,idx)
    rng=np.random.default_rng([s,89,221])
    xx=j.zeros((320,5000,44))
    yy=j.zeros((320,5000,ag.policy.actions))
    groups=[[] for i in range(3)]
    rows=[]
    st=opt.init(p)
    @jax.jit
    def original_indices(i,limit):
        r,t=jax.random.split(key(s,i+300))
        b=jax.random.randint(r,(64,),0,limit)
        v=jax.random.randint(t,(64,),500*(b//32),500*(1+b//32))
        return j.stack([b,v],-1)
    for k in range(1,11):
        ix=rng.choice(45,32,replace=False)
        x,y=roll(p,'train',ix,k)
        off=(k-1)*32
        xx=jax.lax.dynamic_update_slice(xx,j.asarray(x),(off,0,0))
        yy=jax.lax.dynamic_update_slice(yy,j.asarray(y),(off,0,0))
        phases=phase(x[:,(k-1)*500:k*500])
        for i,grp in enumerate(groups):
            grp.append(np.argwhere(phases==i)+[off,(k-1)*500])
        bins=[np.concatenate(grp) for grp in groups]
        count=[len(v) for v in bins]
        note('phases',count)
        if m=='Balanced':
            rand=np.random.default_rng([s,115,k])
            active=[v for v in bins if len(v)]
            choices=rand.integers(len(active),size=(400,64))
            idx=np.empty((400,64,2),'i')
            for c,arr in enumerate(active):
                mask=choices==c
                idx[mask]=arr[rand.integers(len(arr),size=mask.sum())]
        else:idx=jax.vmap(original_indices,in_axes=(0,None))(j.arange(400*(k-1),400*k),32*k)
        for startstep in range(0,400,100):
            (p,st),err=block((p,st),xx,yy,idx[startstep:startstep+100])
            val=float(err.mean())
            assert np.isfinite(val)
            rows.append({'train/updates':(k-1)*400+startstep+100,'train/loss':val,'train/seconds':time.monotonic()-start,
                         'train/fresh_steps':8000*k*(k+1),'train/labels':k*16000,'train/ready_labels':count[-1]})
            write(path.with_suffix('.progress'),rows=rows)
            note(rows[-1])
    save_model(path,p,rows,PLAN)
    return p

def run(s,m):
    proof=json.loads((out(115)/'preflight.json').read_text())
    assert digest(SRC)==proof['source'] and digest(LIB)==proof['lib'] and digest(Path(__file__).with_name('push_batch.py'))==proof['python']
    g=Game(89,s)
    ag=Agent('ASTEROID',2,2 if m=='Hierarchy' else 4,True,5000)
    roll=runner(g,m,ag)
    p=load_model(modeldir(89,s)/'ASTEROIDFull.msgpack') if m in PUSH[:4] else fit(g,m,ag,roll)
    for sp in SPLITS:
        f=raw(115,s,m,sp)
        if f.exists():continue
        w=g.sets[sp]['world']
        np.testing.assert_array_equal(original(89,s,'ASTEROIDFull',sp)['world'],w)
        start=time.monotonic()
        data=roll(p,sp,np.arange(50),10)
        assert np.isfinite(data['reward']).all()
        write(f,seed=s,split=sp,eval_seed=ES,method=m,protocol=digest(PLAN),world=w,length=np.full((50,10),500),
              seconds=time.monotonic()-start,**data)
