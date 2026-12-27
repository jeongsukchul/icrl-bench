"""Post-hoc CPU check. Replay only the first episode from archived E89 starts."""
from push91 import *
import csv
def replay(s,full):
    g=Game(89,s)
    ix=np.arange(50 if full else 8)
    n=len(ix)
    for b in (['ASTEROID'] if full else ['DPT','ASTEROID']):
        p=load_model(modeldir(89,s)/(b+'Full.msgpack'))
        ag=Agent(b,2,4,True,5000)
        @jax.jit
        def policy(st,q):
            return ag.act(p,st,q,key(ES,0),0,0)
        @jax.jit
        def update(st,x):
            return ag.update(p,st,0,x,j.ones(n,bool),j.zeros(n,bool),(st[3],st[4]))
        for sp in (['OOD'] if full else SPLITS):
            ref=np.load(raw(89,s,b+'Full',sp))
            st=ag.init(n)
            envs=[setup(g.tasks[sp][i]) for i in ix]
            try:
                for i,e in enumerate(envs):e._last_rand_vec=ref['world'][i,0].copy()
                o=np.stack([e.reset(seed=ES+100*i)[0] for i,e in enumerate(envs)])
                start=o[:,4:7].copy()
                goal=ref['world'][ix,0,3:5]
                np.testing.assert_allclose([e._target_pos[:2] for e in envs],goal,atol=1e-6)
                positions=[o[:,:7].copy()]
                total=np.zeros(n)
                ok=np.zeros(n,bool)
                for t in range(500):
                    q=np.c_[o[:,:36],np.zeros(n),np.full(n,t/500)].astype('f')
                    a=np.asarray(policy(st,q)[0])
                    o,r,done,tr,info=zip(*(e.step(u.copy()) for e,u in zip(envs,a)))
                    o=np.asarray(o); r=np.asarray(r)
                    positions.append(o[:,:7].copy())
                    total+=r
                    ok|=[bool(i['success']) for i in info]
                    st=update(st,np.c_[q,a,np.full(n,t==499),r/10].astype('f'))
                obs=np.array(positions)
                delta=obs[:,:,:3]-obs[:,:,4:7]+[.005,0,0]
                near=np.linalg.norm(delta[:,:,:2],axis=2)<=.02
                ready=near&(np.abs(delta[:,:,2])<=.04)
                moved=np.linalg.norm(obs[:,:,4:6]-start[None,:,:2],axis=2).max(0)
                for i in ix:
                    yield [s,b,sp,i,near[:,i].sum(),ready[:,i].sum(),moved[i],int(ok[i]),total[i],ref['reward'][i,0]]
            finally:
                for e in envs:e.close()
if __name__=='__main__':
    check()
    s=int(sys.argv[1])
    full='--full' in sys.argv
    suffix='_full' if full else ''
    with (ROOT/f'reports/cross_task_audit/push_replay{s}{suffix}.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['seed','method','split','task','near_steps','push_ready_steps','puck_max','success','R','archived'])
        for row in replay(s,full):w.writerow(row);f.flush()
