"""E120. A successful endpoint is public only after its terminal transition."""
import time,sys
import numpy as np
from prefix_spec import ROOT,REPO,SEEDS,SPLITS,out,modeldir,raw,digest,write,note
E=120
D=out(E)
SPEC=REPO/'research/protocols/20261220_route_memory.md'
KINDS=('FM','Gaussian')
ARMS=('DPTFull','ASTEROIDFull','PointFull','Gaussian1Full','FM1Full','TruthAdapt','ProjectFM','ProjectGaussian','MemoryFM','MemoryGaussian')
def check():
    assert digest(SPEC)==digest(D/'registered.md')
    for folder in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((folder/f).exists() for f in ('STOP','PAUSE')):raise SystemExit(8)

def run(s):
    import jax
    import jax.numpy as j
    from control_run import Deploy,Controller,features,params,Game,load_model
    from prefix_model import append,encode
    from usage_report import read
    class Memory(Deploy):
        route_trace=True
        def init(self,n):
            mem,num,last,_=super().init(n)
            return mem,num,last,j.zeros((n,5)),j.zeros(n,bool),j.zeros(n)
        def act(self,p,state,q,rng,ep,mode):
            mem,num,last,saved,found,location=state
            def sample(_):
                noise,_=jax.random.split(rng)
                eps=jax.random.normal(noise,(len(q),1,4))
                mask=j.arange(self.length)[None]<num[:,None]
                z=self.base.est.apply(p['est'],mem,mask,noise,1,noise=eps)[:,0]
                gate=jax.nn.one_hot(j.argmax(z[:,:3],axis=1),3)
                y=j.where(found,location,z[:,3])
                return j.concatenate([gate,y[:,None],z[:,3:4]],axis=-1)
            codes=jax.lax.cond(last==ep,lambda _:saved,sample,None)
            a=Controller(self.e).apply(p['actor'],features(self.e,q,codes[:,:4]))
            return a,codes
        def update(self,p,state,ep,x,valid,success,z):
            mem,num,_,_,found,location=state
            # Public transition ends in next_x, next_y, collision, done, reward.
            assert x.shape[1]==14
            hit=valid & (x[:,-1]>0)
            mem,num=append((mem,num),encode(p['estmem'],x),valid)
            return mem,num,ep,z,found|hit,j.where(hit,x[:,-4],location)
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    check()
    g=Game(81,s)
    actor=params(93,s,'Adapt')
    for kind in KINDS:
        ag=Memory(g,kind)
        collect=g.make_roll(ag,False)
        p={**load_model(modeldir(81,s)/('Fit'+kind+'Full.msgpack')),'actor':actor}
        assert set(p)=={'actor','est','estmem'}
        for sid,sp in enumerate(SPLITS):
            check()
            m='Memory'+kind
            path=raw(E,s,m,sp)
            if path.exists():continue
            start=time.monotonic()
            base=read(116,s,'Project'+kind,sp)
            world,starts=(g.sets[sp][k] for k in ('world','starts'))
            np.testing.assert_equal(world,base['world'])
            np.testing.assert_equal(starts,base['starts'])
            r,c,y,l,proposal,xy,passed=collect(p,sp,np.arange(g.n),g.k,0,g.es+sid)
            z=proposal[:,:,:4]
            dist=np.linalg.norm(xy-np.stack([np.ones(g.n),world[:,1]],-1)[:,None],axis=-1)
            write(path,seed=s,method=m,eval_seed=g.es,split=sp,protocol=digest(SPEC),reward=r,
                  success=y,length=l,cost=c,budget=np.zeros(g.n),world=world,starts=starts,
                  z=z,proposed_y=proposal[:,:,4],passed=passed,final_xy=xy,distance=dist,
                  seconds=time.monotonic()-start)
            note(s,m,sp,r.sum(1).mean(),c.mean(),time.monotonic()-start)
if __name__=='__main__':run(int(sys.argv[1]))
