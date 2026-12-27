"""E122 independent HiddenRoute worlds and shared E123 study constants."""
import sys,time
import numpy as np
from prefix_spec import (ROOT, REPO, SEEDS, SPLITS, out, modeldir, raw, digest, write, note)
PLAN=REPO/'research/protocols/20261220_reward_transfer.md'
ES=(2026123001,2026123011,2026123021)
SOURCES=('DPTFull','ASTEROIDFull')
EST=('FM','Gaussian')
MODES=('Project','Memory','First','Second')
ARMS=SOURCES+('TruthAdapt',)+tuple(m+k for k in EST for m in MODES)
TASK={81:'HiddenRoute',80:'DarkPoint',84:'Room10',90:'Alchemy'}
HEADS=('Gaussian','GMM4','FM','OldGaussian')

def guard(e):
    assert digest(PLAN)==digest(out(e)/'registered.md')
    for folder in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((folder/f).exists() for f in ('STOP','PAUSE')):raise SystemExit(8)

def route(es,sp):
    offset=10000*(1+SPLITS.index(sp))
    rng=np.random.default_rng(es+offset)
    gain=(.68,.86) if sp=='OOD' else (.9,1.1)
    return dict(world=np.stack((rng.integers(3,size=256),rng.uniform(-.75,.75,256),
                               rng.uniform(*gain,size=256)),1).astype('f'),
                starts=np.random.default_rng(es+offset+23).uniform(-1,1,(256,20,2)))

def run(seed):
    from control_run import Deploy,Controller,features,params,Game,load_model,Collector
    from prefix_model import Agent,append,encode
    import jax
    import jax.numpy as j
    class Position(Deploy):
        route_trace=True
        def init(self,n):
            mem,num,last,_=super().init(n)
            return mem,num,last,j.zeros((n,5)),j.zeros(n,j.int32),j.zeros(n),j.zeros(n),j.zeros(n)
        def act(self,p,state,q,rng,ep,mode):
            mem,num,last,saved,hits,first,second,latest=state
            def sample(_):
                key,_=jax.random.split(rng)
                eps=jax.random.normal(key,(len(q),1,4))
                mask=j.arange(self.length)[None]<num[:,None]
                z=self.base.est.apply(p['est'],mem,mask,key,1,noise=eps)[:,0]
                gate=jax.nn.one_hot(z[:,:3].argmax(1),3)
                loc=j.where(mode==1,latest,j.where((mode==3)&(hits>=2),second,first))
                y=j.where((hits==0)|(mode==0),z[:,3],loc)
                return j.concatenate((gate,y[:,None],z[:,3:4]),-1)
            z=jax.lax.cond(last==ep,lambda _:saved,sample,None)
            return Controller(81).apply(p['actor'],features(81,q,z[:,:4])),z
        def update(self,p,state,ep,x,valid,success,z):
            mem,num,_,_,hits,first,second,latest=state
            hit=valid & (x[:,-1]>0)
            y=x[:,-4]
            mem,num=append((mem,num),encode(p['estmem'],x),valid)
            return (mem,num,ep,z,hits+hit.astype(j.int32),j.where(hit&(hits==0),y,first),
                    j.where(hit&(hits==1),y,second),j.where(hit,y,latest))
    guard(122)
    assert seed in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(81,seed)
    actor=params(93,seed,'Adapt')
    for kind in (*EST,'direct','truth'):
        if kind in EST:
            a=Position(g,kind)
            p={**load_model(modeldir(81,seed)/('Fit'+kind+'Full.msgpack')),'actor':actor}
            choices=[(m+kind,p) for m in MODES]
        elif kind=='direct':
            a=Agent('DPT',4,2,True,1500)
            choices=[(m,load_model(modeldir(81,seed)/(m+'.msgpack'))) for m in SOURCES]
        else:
            a=Collector(81)
            choices=[('TruthAdapt',dict(actor=actor))]
        collect=g.make_roll(a,False)
        for mode,(method,p) in enumerate(choices):
            for sid,sp in enumerate(SPLITS):
                target=raw(122,seed,method,sp)
                if target.exists(): continue
                pieces=[]
                start=time.monotonic()
                for es in ES:
                    guard(122)
                    g.sets[sp]=scene=route(es,sp)
                    w=scene['world']
                    if kind=='truth':p['code']=j.asarray(np.c_[np.eye(3)[w[:,0].astype(int)],w[:,1]],j.float32)
                    r,c,y,l,*trace=collect(p,sp,np.arange(g.n),g.k,mode,es+sid)
                    piece=dict(reward=r,cost=c,success=y,length=l,budget=np.zeros(g.n),**scene)
                    if trace:
                        z,xy,passed=trace
                        piece.update(z=z[:,:,:4],proposed_y=z[:,:,4],final_xy=xy,passed=passed)
                    pieces.append(piece)
                write(target,seed=seed,eval_seed=ES,method=method,split=sp,protocol=digest(PLAN),
                      seconds=time.monotonic()-start,**{k:np.concatenate([b[k] for b in pieces]) for k in pieces[0]})
                note(seed,method,sp,'saved',time.monotonic()-start)
if __name__=='__main__':run(int(sys.argv[1]))
