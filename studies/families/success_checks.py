"""CPU tests check masking, event targets, interventions and replay schedules before dispatch."""
from types import SimpleNamespace
from success_train import *
from prefix_model import Memory,encode
from prefix_world import key
def test():
    for h,a,d,w,z in [(80,2,18,34,27),(80,2,18,52,45),(81,2,4,14,7),(177,40,69,83,41)]:
        g=SimpleNamespace(e=h,a=a,d=d,k=10,h=20)
        ag=agent(g,'Memory')
        x=j.zeros((2,5,w)).at[:,0,-1].set(1).at[:,1,-2].set(1)
        if h==177:x=x.at[:,1,55].set(1)
        target=events(x,h==177)
        np.testing.assert_array_equal(target[0],np.eye(5,2))
        enc=Memory().init(key(42,71),x)
        mem=encode(enc,x)
        q=j.zeros((2,z))
        mask=j.arange(5)[None,:]<j.array([0,2])[:,None]
        weights=ag.policy.init(key(42,72),mem,mask,q,j.zeros((2,0,1)))
        params={'policy':weights}
        def objective(p,m,tok):
            logits=ag.logits(p,m,mask,q,key(42,1))[0]
            return logits.mean()+ag.event_loss(p,m,mask,tok)
        grad=jax.grad(objective)(params,mem,x)
        assert all(np.isfinite(a).all() for a in jax.tree.leaves(grad))
        orig=objective(params,mem,x)
        np.testing.assert_array_equal(orig,objective(params,j.where(mask[:,:,None],mem,42),j.where(mask[:,:,None],x,1)))
        for b,name in enumerate(ABLATE):
            policy=agent(g,name).policy
            summ=policy.apply(weights,mem,mask,method=policy.summaries)
            assert (summ[:,b]==0).all() and (summ[0]==0).all()
        print('memory ok',h,w)
    for i in (204,205):
        for s in seeds(i):
            path=origin(i,s)
            post=[]
            for k in range(20):
                with np.load(path/f'stage{k}.npz') as f:
                    x,t=f['0'],f['4']
                    post.extend(((x[:,:,-1]>0)&(np.arange(x.shape[1])<t[:,None])).any(1))
            for ratio in (16,48):stratify(s,np.array(post),ratio)
            print(i,s,'post',sum(post))
    for i in VALID:
        for sp in SPLITS:assert digest(out(i)/(sp+'.npz'))==json.loads((out(i)/'worlds.json').read_text())[sp]
    for i in BASE:
        guard(i)
        if i not in FORK:write(out(i)/'tested',test='causal-memory-v1')
if __name__=='__main__':test()
