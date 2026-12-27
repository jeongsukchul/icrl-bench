"""Finite horizon two-arm experiment. DP uses the ID prior and the public cue."""
from common import *
from functools import lru_cache
from scipy.special import betaincinv
K=20
N=4096
ES=2026122423
TASKS=['beta','cue50','cue75','cue100']
METHODS=['Greedy','TS','Fixed5','First','Matched','DP']
@lru_cache(None)
def policy_table(q):
    # q=-1 indicates independent Beta uniforms. Finite tasks use cue states 0/1/2.
    @lru_cache(None)
    def V(a,b,c,d,u):
        if a+b+c+d==K:return 0.
        w0=.6**(a+d)*.4**(b+c)
        w1=.4**(a+d)*.6**(b+c)
        if u:
            w0*=q if u==1 else 1-q
            w1*=q if u==2 else 1-q
        p=w0/(w0+w1)
        def value(arm):
            hit=[a,b,c,d]; hit[arm*2]+=1
            miss=[a,b,c,d]; miss[arm*2+1]+=1
            if q<0:
                ph=(1+a)/(2+a+b) if not arm else (1+c)/(2+c+d)
            else:
                left=.6 if not arm else .4
                ph=p*left+(1-p)*(1-left)
            if q>=0 and not u:
                h1=p*left*q+(1-p)*(1-left)*(1-q)
                future=h1*V(*hit,1)+(ph-h1)*V(*hit,2)
            else:
                future=ph*V(*hit,u)
            return ph+future+(1-ph)*V(*miss,u)
        l,r=value(0),value(1)
        table[a,b,c,d,u]=2 if abs(r-l)<1e-10 else int(r>l)
        return max(l,r)
    table=np.full((K+1,)*4+(3,),-1,np.int8)
    expected=V(0,0,0,0,0)
    return table,expected
def run(seed,sp,q):
    rng=np.random.default_rng([ES,seed,0 if sp=='ID' else 1])
    if q<0:
        a=1 if sp=='ID' else 2
        probs=rng.beta(a,a,size=(N,2))
    else:
        best=(rng.random(N)>(.5 if sp=='ID' else .8)).astype(int)
        probs=np.where(best[:,None]==np.arange(2),.6,.4)
        cue=1+np.where(rng.random(N)<q,best,1-best)
    reward_uniform=rng.random((K,N,2));noise=rng.random((K,N,2))
    tie=rng.integers(2,size=(K,N))
    table,expected=policy_table(q)
    ys=[];acts=[]
    for m in METHODS:
        cnt=np.zeros((N,2,2),int)
        u=np.zeros(N,int)
        y=np.zeros((N,K),np.int8)
        act=np.zeros_like(y)
        idx=np.arange(N)
        for t in range(K):
            wins=cnt[:,:,0]+1
            losses=cnt[:,:,1]+1
            seen=wins.sum(1)>2
            if m=='DP':
                a=table[(*cnt.reshape(N,4).T,u)]
                assert (a>=0).all()
                a=np.where(a==2,tie[t],a)
            else:
                if q<0:
                    mean=wins/(wins+losses)
                    vals=betaincinv(wins,losses,noise[t])
                    post=(vals[:,1]>vals[:,0]).astype(int)
                    diff=mean[:,0]-mean[:,1]
                else:
                    z=(wins[:,0]+losses[:,1]-wins[:,1]-losses[:,0])*np.log(1.5)
                    if q==1.:
                        prob=np.where(u>0,(u==1).astype(float),1/(1+np.exp(-z)))
                    else:
                        z+=np.select([u==1,u==2],[1.,-1.])*np.log(q/(1-q))
                        prob=1/(1+np.exp(-z))
                    diff=prob-.5
                    post=(noise[t,:,0]>prob).astype(int)
                greedy=np.where(abs(diff)<1e-12,tie[t],(diff<0).astype(int))
                if m=='First':use=seen
                elif m=='Matched':use=t>=cut
                elif m=='Fixed5':use=t>=5
                else:use=m=='Greedy'
                a=np.where(use,greedy,post)
            hit=reward_uniform[t,idx,a]<probs[idx,a]
            cnt[idx,a,(~hit).astype(int)]+=1
            if q>=0:u=np.where((u==0)&hit,cue,u)
            y[:,t]=hit;act[:,t]=a
        if m=='First':
            cut=rng.permutation(np.where(y.any(1),y.argmax(1)+1,K))
        ys.append(y);acts.append(act)
    return np.stack(ys),np.stack(acts),probs,expected,cut
if __name__=='__main__':
    for seed in [42,43,44]:
        for sp in SPLITS:
            rows=[run(seed,sp,q) for q in (-1,.5,.75,1.)]
            rr,aa,pp,vv,cc=map(np.stack,zip(*rows))
            save('E23',seed,sp,[t+'_'+m for t in TASKS for m in METHODS],rr.reshape(-1,N,K),action=aa,prob=pp,expected_id=vv,matched_cut=cc)
