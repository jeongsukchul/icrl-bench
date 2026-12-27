"""Offline positive control: two identical walks, reward at one of two visited cells."""
import jax, numpy as np, jax.numpy as j
from prefix_run import Agent,encode,load_model,key,modeldir
from prefix_spec import ROOM,SEEDS,TASKS,out,write
def probe(e,s):
    _,n,k,h,l,_,d,a,_=TASKS[e]
    w=int(TASKS[e][0][4:])
    # Reach two different cells in the first episode then spend an episode at the origin.
    radius=np.arange(1,w)
    right=np.stack((radius,0*radius),-1)
    goals=np.concatenate((right,right[:,::-1]))
    pos=np.zeros_like(goals)
    tokens=[]
    for i in range(2*h):
        if i==h:pos=np.zeros_like(pos)
        u=min(i//(w-1),3) if i<3*(w-1) else 4
        nxt=pos+np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[u]
        tm=np.broadcast_to([i//h/k,(i%h)/h],pos.shape)
        tok=np.c_[pos*2/(w-1)-1,tm,np.broadcast_to(np.eye(5)[u],(len(pos),5)),nxt*2/(w-1)-1,
                  np.full(len(pos),i%h==h-1),(nxt==goals).all(1)]
        tokens.append(tok)
        pos=nxt
    x=np.asarray(tokens,'f').swapaxes(0,1)
    assert (x[:,:h,-1].sum(1)>0).all() and not x[:,h:,-1].any()
    # Only the reward identifies the goal. A deterministic reader should recover it.
    np.testing.assert_allclose(x[np.arange(len(x)),x[:,:,-1].argmax(1),-4:-2],goals*2/(w-1)-1,atol=1e-6)
    q=j.tile(j.array([[-1.,-1.,2/k,0.]]),(len(x),1))
    y=np.repeat([0,2],w-1)
    rows=[]
    for m in ('DPT','ASTEROID'):
        for c in ('Short','Full'):
            f=modeldir(e,s)/(m+c+'.msgpack')
            if not f.with_suffix('.json').exists():continue
            p=load_model(f)
            ag=Agent(m,d,a,False,l if c=='Short' else k*h)
            visible=j.asarray(x[:,-ag.length:])
            logits=ag.policy.apply(p['policy'],encode(p['polmem'],visible),j.ones(visible.shape[:2],bool),q,j.zeros((len(x),0,1)))
            prob=np.asarray(jax.nn.softmax(logits))
            diff=np.abs(prob[:w-1]-prob[w-1:]).sum(1).mean()/2
            if c=='Short':assert diff<1e-5
            rows.append(dict(method=m+c,seed=s,grid=w,n=len(x),correct_prob=float(prob[np.arange(len(x)),y].mean()),paired_tv=float(diff)))
    write(out(e)/f'read-s{s}.json',rows=rows)
    return rows
if __name__=='__main__':
    import sys
    for e in ROOM:
        for s in SEEDS:
            if (modeldir(e,s)/'DPTFull.json').exists():print(probe(e,s))
