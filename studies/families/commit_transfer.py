"""Reacher3 and HiddenRoute. Direct policies output movement commands, never goal plans."""
import ctypes as ct
import sys
from commit_specs import *
from screen_world import World,dep
from screen_fit import Est,Adapt,rollout,torch,nn

def world(e,sp):
    w=World(e-3,sp)
    if sp=='train':return w
    _,n,k,_,es=TASKS[e]
    offset=10000*(1+SPLITS.index(sp))
    rng=np.random.default_rng(es+offset)
    w.n=n
    w.starts=np.random.default_rng(es+offset+23).uniform(-1,1,(n,k,2))
    if e==77:
        theta=rng.uniform(-np.pi,np.pi,(n,3))
        r=np.sqrt(rng.uniform(.15**2 if sp=='OOD' else 0,.195**2,theta.shape))
        w.task=np.stack([r*np.cos(theta),r*np.sin(theta)],-1).astype('f')
        w.z=w.task.reshape(n,6)/.195
    else:
        a=rng.integers(0,3,n)
        y=rng.uniform(-.75,.75,n)
        gain=rng.uniform(*((.68,.86) if sp=='OOD' else (.9,1.1)),size=n)
        w.task=np.stack([a,y,gain],1).astype('f')
        w.z=np.c_[np.eye(3)[a],y].astype('f')
    return w

class Direct(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.inp=nn.Linear(10,48)
        self.pos=nn.Parameter(.02*torch.randn(1,w.k,48))
        self.block=nn.TransformerEncoderLayer(48,4,96,dropout=0,batch_first=True,norm_first=True)
        self.mask=torch.ones(w.k,w.k,dtype=torch.bool).triu(1)
        self.actor=nn.Sequential(nn.Linear(48+14,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,2),nn.Tanh())
    def history(self,h):
        return self.block(self.inp(h)+self.pos,src_mask=self.mask)
    def predict(self,h,q):
        return self.actor(torch.cat((h,q),-1))

def ptr(x):
    assert x.flags.c_contiguous and x.dtype==np.float64
    return ct.c_void_p(x.ctypes.data)
def reach(w,ids,k,act):
    n=len(ids)
    lib=ct.CDLL(str(dep/'commit_reach.so'))
    lib.create.restype=ct.c_void_p
    model=ct.c_void_p(w.env.physics.model.ptr._address)
    starts=w.starts[ids,k]*[np.pi,np.deg2rad(160)]
    goals=np.ascontiguousarray(w.task[ids],'d')
    lanes=ct.c_void_p(lib.create(model,n,ptr(starts)))
    obs=np.empty((n,14))
    labels=np.empty((n,2))
    rewards=np.empty(n)
    output=np.empty((n,7))
    total=np.zeros(n)
    samples=[]
    try:
        for t in range(300):
            lib.query(model,lanes,n,t,ptr(goals),ptr(obs),ptr(labels))
            if act is None:u=labels
            else:u=act(obs)
            samples.append(np.c_[obs,labels].astype('f'))
            lib.advance(model,lanes,n,ptr(goals),ptr(u),ptr(rewards))
            total+=rewards
    finally:lib.finish(lanes,n,ptr(output))
    return total,output[:,0]>0,np.zeros(n),np.full(n,300),output[:,1:],np.stack(samples,1)

def route(w,ids,k,act):
    n=len(ids)
    gate,y,gain=w.task[ids].T
    pos=np.c_[np.zeros(n),w.starts[ids,k,0]*(.30 if w.sp=='OOD' else .12)]
    active=np.ones(n,bool)
    hit=np.zeros(n,bool)
    crash=hit.copy()
    last=np.zeros_like(pos)
    length=np.full(n,w.h)
    samples=[]
    for t in range(w.h):
        left=pos[:,0]<.5
        dest=np.c_[np.where(left,.5,1.),np.where(left,.6*(gate-1),y)]
        delta=dest-pos
        speed=.055*gain
        label=delta/np.maximum(speed,np.linalg.norm(delta,axis=1))[:,None]
        obs=np.c_[pos,last,left,np.full(n,t/75),np.zeros((n,8))]
        samples.append(np.c_[obs,label].astype('f'))
        u=label if act is None else act(obs)
        u=u/np.maximum(1,np.linalg.norm(u,axis=1))[:,None]
        step=speed[:,None]*u
        cross=left&active&(pos[:,0]+step[:,0]>=.5-1e-10)
        step[cross]*=((.5-pos[cross,0])/np.maximum(1e-12,step[cross,0]))[:,None]
        # Every movement from the left must pass the same wall test.
        pos[active]+=step[active]
        pos[cross,0]=.5
        fail=cross&(abs(pos[:,1]-.6*(gate-1))>.10)
        success=active&(np.hypot(pos[:,0]-1,pos[:,1]-y)<.115)
        length[success|fail]=t+1
        hit|=success
        crash|=fail
        active&=~(success|fail)
        last=u
    return hit.astype(float),hit,crash.astype(float),length,np.c_[pos,np.zeros((n,4))],np.stack(samples,1)

@torch.no_grad()
def collect(w,ids,policy,kmax,train):
    n=len(ids)
    h=torch.zeros(n,w.k,10)
    arrays=[]
    labels=[]
    for k in range(kmax):
        if policy is not None:
            c=policy.history(h)[:,k]
            def act(obs):return policy.predict(c,torch.tensor(obs,dtype=torch.float32)).numpy().astype('d')
        result=(reach if w.e==74 else route)(w,ids,k,None if policy is None else act)
        r,y,cost,length,obs,pairs=result
        if train and (policy is None or k==kmax-1):labels.append((k,pairs,length))
        if k+1<kmax:h[:,k+1]=torch.tensor(np.c_[obs,r/w.h,y,cost,length/w.h])
        arrays.append((r,y,cost,length))
    data=dict(zip(('reward','success','cost','length'),map(lambda seq:np.stack(seq,1),zip(*arrays))))
    return h,labels,data

def train(e,s,w,m):
    torch.manual_seed(s)
    rng=np.random.default_rng(s)
    t=time.monotonic()
    policy=Direct(w)
    online=m=='ASTEROID'
    rounds=w.k if online else 1
    path=folder(e,s)/(m+'.pt')
    if path.exists() and path.with_suffix('.json').exists():
        assert digest(path)==json.loads(path.with_suffix('.json').read_text())['sha']
        policy.load_state_dict(torch.load(path,weights_only=True))
        return policy.eval()
    hist=[];pairs=[];episodes=[];lengths=[]
    fresh=queries=0
    rows=[]
    for k in range(1,rounds+1):
        check(e)
        ids=rng.choice(w.n,32,replace=False) if online else np.arange(w.n)
        h,labels,data=collect(w,ids,None if k==1 else policy.eval(),k if online else w.k,True)
        if online:fresh+=int(data['length'].sum())
        queries+=int(data['length'].sum())
        for ep,xy,l in labels:
            hist.append(h)
            pairs.append(torch.from_numpy(xy))
            episodes.append(torch.full((len(l),),ep))
            lengths.append(l)
        X,Y,E,L=torch.cat(hist),torch.cat(pairs),torch.cat(episodes),np.concatenate(lengths)
        opt=torch.optim.AdamW(policy.parameters(),lr=.001)
        policy.train()
        for it in range(3000//rounds):
            ix=rng.integers(len(L),size=64)
            ctx=policy.history(X[ix])[torch.arange(64),E[ix]]
            batch=Y[ix,rng.integers(L[ix])]
            loss=(policy.predict(ctx,batch[:,:14])-batch[:,14:]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(),1.)
            opt.step()
            if (it+1)%100==0 or it+1==3000//rounds:
                rows.append({'train/updates':(k-1)*(3000//rounds)+it+1,'train/loss':float(loss.detach()),
                             'train/fresh_steps':fresh,'train/labels':int(L.sum()),'train/seconds':time.monotonic()-t})
        note(e,s,m,k,rows[-1])
    torch.save(policy.state_dict(),path)
    write(path.with_suffix('.json'),rows=rows,sha=digest(path),expert_queries=queries,training_labels=int(L.sum()),protocol=digest(SPEC))
    return policy.eval()

def test(w):
    ids=np.arange(10)
    _,_,d=collect(w,ids,None,1,False)
    _,r,y,c,l=w.roll(ids,0,w.z[ids])
    for a,b in zip((r,y,c,l),d.values()):np.testing.assert_allclose(a,b[:,0],atol=1e-6)
def main(e,s):
    check(e)
    folder(e,s).mkdir(exist_ok=True,parents=True)
    trainw=world(e,'train')
    tests={sp:world(e,sp) for sp in SPLITS}
    for w in tests.values():
        test(w)
        assert set(map(bytes,trainw.task)).isdisjoint(map(bytes,w.task))
    note('validated expert commands',e,s)
    root=ROOT/f'raw/E{e-3}-{s}'
    for m in methods(e):
        if all(raw(e,s,m,sp).exists() for sp in SPLITS):continue
        direct=m in ('DPT','ASTEROID')
        if direct:
            actor=train(e,s,trainw,m)
            src=folder(e,s)/(m+'.pt')
        else:
            a='Point' if m=='Point' else 'fm' if m.startswith('FM') else 'gaussian'
            src=root/(a+'.pt')
            est=Est(trainw,a)
            est.load_state_dict(torch.load(src,weights_only=True))
            est.eval()
            actor=None
            if 'Relation' in m:
                actor=Adapt(trainw.d)
                actor.load_state_dict(torch.load(root/(a+'Relation.pt'),weights_only=True))
                actor.eval()
        for i,(sp,w) in enumerate(tests.items()):
            if raw(e,s,m,sp).exists():continue
            tick=time.monotonic()
            if direct:_,_,data=collect(w,np.arange(w.n),actor,w.k,False)
            else:_,data=rollout(w,np.arange(w.n),TASKS[e][-1]+i+200,est,actor,m.endswith('Hold'))
            if e==77:data.pop('cost')
            else:data['budget']=np.zeros(w.n)
            save(e,s,m,sp,'commit_transfer.py',world=w.task,starts=w.starts,weights=digest(src),seconds=time.monotonic()-tick,**data)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
