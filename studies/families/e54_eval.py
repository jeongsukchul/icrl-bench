"""ASTEROID environments. Supervise identical goal-conditioned BC on training goals alone."""
import sys
from common import note,write
from e54_specs import *
import torch
from torch import nn
sys.path.insert(0,str(REF))
from environments.darkroom_env import DarkroomEnv,DarkroomEnvVec
torch.set_num_threads(1)

def mlp(n,m):
    return nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,m))

def features(visited,pos,flag,d):
    return np.concatenate([visited,(2*pos/(d-1)-1)*flag[:,None],flag[:,None]],axis=1).astype(np.float32)

def examples(d,train,seed):
    rng=np.random.default_rng(seed)
    # One snapshot per random search episode. Causal reward is observed on post-action cells.
    n=512
    goal=train[rng.integers(len(train),size=n)]
    seen=np.zeros((n,d*d),bool)
    hit=np.zeros(n,bool)
    memory=np.zeros_like(goal)
    rows=np.arange(n)
    dataset=[]
    for k in range(K):
        dataset.append(features(seen,memory,hit,d))
        dest=rng.integers(d,size=(n,2))
        state=np.zeros_like(dest)
        for t in range(2*d):
            ax=(state[:,0]==dest[:,0]).astype(int)
            state[rows,ax]+=np.sign(dest[rows,ax]-state[rows,ax])
            seen[rows,state[:,0]*d+state[:,1]]=True
            found=(state==goal).all(1)
            memory[found]=state[found]
            hit|=found
    return torch.tensor(np.concatenate(dataset)),torch.tensor(np.tile(2*goal/(d-1)-1,(K,1)),dtype=torch.float32)

def fit(seed,case):
    d,h,n=CASES[case]
    train,test=grids(d)
    torch.manual_seed(seed)
    ctrl=mlp(2,5)
    # Distill the original x-first expert at every state for every training goal.
    grid=np.indices((d,d)).reshape(2,-1).T
    labels=[]
    for g in train:
        teacher=DarkroomEnv(d,g,h)
        labels.extend([teacher.opt_action(x).argmax() for x in grid])
    labels=torch.tensor(np.asarray(labels),dtype=torch.long)
    delta=torch.tensor((train[:,None]-grid).reshape(-1,2),dtype=torch.float32)
    opt=torch.optim.Adam(ctrl.parameters(),lr=.004)
    for i in range(1500):
        j=torch.randint(len(labels),(256,))
        loss=nn.functional.cross_entropy(ctrl(delta[j]),labels[j])
        opt.zero_grad();loss.backward();opt.step()
    acc=(ctrl(delta).argmax(-1)==labels).float().mean().item()
    X,Y=examples(d,train,seed+590)
    size=X.shape[-1]
    nets={'FM':mlp(size+3,2),'Gaussian':mlp(size,4),'Point':mlp(size,2)}
    optim=torch.optim.AdamW([p for net in nets.values() for p in net.parameters()],lr=.001)
    losses=[]
    for i in range(2000):
        j=torch.randint(len(Y),(128,))
        x,y=X[j],Y[j]
        eps=torch.randn_like(y)
        t=torch.rand(len(y),1)
        v=nets['FM'](torch.cat((x,eps*(1-t)+y*t,t),1))
        mu,ls=nets['Gaussian'](x).chunk(2,dim=-1)
        ls=ls.clamp(-4,1)
        parts=torch.stack([((v-y+eps)**2).mean(),(ls+.5*((y-mu)*torch.exp(-ls))**2).mean(),
                           ((nets['Point'](x)-y)**2).mean()])
        optim.zero_grad();parts.sum().backward();optim.step()
        losses.append(parts.detach().numpy())
    assert np.isfinite(losses).all()
    weights=dict(BC=ctrl.state_dict(),**{k:m.state_dict() for k,m in nets.items()})
    torch.save(weights,model(seed,case))
    note(case,seed,'BC acc',acc,'losses',np.mean(losses[-100:],0))
    coords=np.indices((2*d-1,2*d-1)).transpose(1,2,0)-(d-1)
    table=ctrl(torch.tensor(coords,dtype=torch.float32)).argmax(-1).numpy()
    return table,nets,acc,np.stack(losses)

@torch.no_grad()
def play(seed,case,sp,table,nets,acc,losses):
    d,H,n=CASES[case]
    train,test=grids(d)
    assert n==len(test)
    # All arms run in one original vector environment.
    m=len(ARMS)
    env=DarkroomEnvVec([DarkroomEnv(d,g,H) for _ in ARMS for g in test])
    rows=np.arange(n*m)
    x=np.arange(n)
    rng=np.random.default_rng([ES,d])
    eps=rng.standard_normal((K+1,n,2)).astype('f')
    order=rng.random((K,n,d*d))
    starts=rng.integers(d,size=(K,n,2))
    if sp=='ID':starts[:]=0
    tape=np.zeros((m,n,K,H),np.int8)
    codes=np.zeros((m,n,K,2),int)
    observed=np.zeros((m,n,K),bool)
    reward=np.zeros((m,n,K),int)
    when=np.full((m,n,K),H+1,int)
    first=np.full((m,n),K,int)
    visited=np.zeros((n*m,d*d),bool)
    memory=np.zeros((n*m,2),int)
    flag=np.zeros(n*m,bool)
    for k in range(K):
        hist=torch.from_numpy(features(visited,memory,flag,d)).reshape(m,n,-1)
        for b,name in [(0,'FM'),(6,'Gaussian')]:
            base=first[b]
            old=base<k
            keys=np.full((6,n),k)
            keys[1,old]=base[old]
            keys[2,old]=K
            y=torch.from_numpy(eps[keys,x])
            if name=='FM':
                for t in range(16):
                    inp=torch.cat([hist[b:b+6],y,torch.full((6,n,1),t/16)],-1)
                    y=y+nets[name](inp)/16
            else:
                mu,ls=nets[name](hist[b:b+6]).chunk(2,-1)
                y=mu+ls.clamp(-4,1).exp()*y
            assert torch.isfinite(y).all()
            codes[b:b+6,:,k]=np.rint((y.numpy()+1)*(d-1)/2).clip(0,d-1)
            for i in (3,4):codes[b+i,old,k]=codes[b,old,base[old]]
        point=nets['Point'](hist[12:14]).numpy()
        codes[12:14,:,k]=np.rint((point+1)*(d-1)/2).clip(0,d-1)
        free=np.where(visited.reshape(m,n,-1)[14],-1,order[k]).argmax(1)
        codes[14,:,k]=np.stack([free//d,free%d],1)
        for i in (5,11,13,14):
            known=flag.reshape(m,n)[i]
            codes[i,known,k]=memory.reshape(m,n,2)[i,known]
        codes[15,:,k]=test
        dest=codes[:,:,k].reshape(-1,2)
        observed[:,:,k]=visited[rows,dest[:,0]*d+dest[:,1]].reshape(m,n)
        state=env.reset()
        state[:]=np.tile(starts[k],(m,1))
        env.states[:]=state
        for t in range(H):
            delta=dest-state.astype(int)+d-1
            action=table[delta[:,0],delta[:,1]].reshape(m,n)
            for b in (0,6):
                prior=first[b]<k
                action[b+4,prior]=tape[b,prior,first[b,prior],t]
            tape[:,:,k,t]=action
            state,r,done,_=env.step(np.eye(5)[action.ravel()])
            loc=state.astype(int)
            visited[rows,loc[:,0]*d+loc[:,1]]=True
            hit=r>0
            memory[hit]=loc[hit]
            flag|=hit
            hits=hit.reshape(m,n)
            reward[:,:,k]+=hits
            when[:,:,k]=np.where(hits,np.minimum(when[:,:,k],t+1),when[:,:,k])
        first=np.where((reward[:,:,k]>0)&(first==K),k,first)
        assert done.all()
    write(path(seed,sp,case),seed=seed,split=sp,case=case,eval_seed=ES,methods=ARMS,hashes=hashes(seed,case),
          reward=reward,when=when,success=reward>0,goals=test,commands=tape,starts=starts,targets=codes,
          visited=observed,eps=eps,table=table,accuracy=acc,losses=losses)
    note(case,seed,sp,'saved')

if __name__=='__main__':
    s=int(sys.argv[1])
    for case in CASES:
        assert not model(s,case).exists()
        data=fit(s,case)
        for sp in SPLITS:play(s,case,sp,*data)
