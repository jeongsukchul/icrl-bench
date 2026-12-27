"""Exploratory same-goal history placebo. Use the original six codes unmodified."""
from fork164_code import *

@jax.jit
def rescore(net,x,l,z):
    b=len(x)
    u,y,live=events(82,x,l)
    def at(ep):
        logits=Event(82).apply(net,u.reshape(b,-1,61),z[:,ep])
        nll=loss_per(82,logits,y.reshape(b,-1,3))
        mask=live&(j.arange(K)[None,:,None]<ep)
        return scores(nll,mask.reshape(b,-1))[:,3]
    return jax.lax.map(at,j.arange(K)).swapaxes(0,1)

def shuffle(s):
    g=game(s)
    actor=params(94,s,'Adapt')
    ref=g.make_roll(Replay(g,None,65),False)
    net=load_model(modeldir(163,s)/'EventFit.msgpack',NET_PLAN)
    for sp in SPLITS:
        dest=D/f'placebo-{s}-{sp}.npz'
        if dest.exists():continue
        group=np.asarray(g.rules[sp].goal)
        rules=np.asarray(g.rules[sp].rules)
        idx=np.arange(N)
        for goal in np.unique(group,axis=0):
            same=np.flatnonzero((group==goal).all(-1))
            idx[same]=np.roll(same,1)
        idx=np.array([i if signature(rules[i])==signature(rules[q]) else q for i,q in enumerate(idx)])
        with np.load(raw(164,s,'Selected',sp)) as f:
            np.testing.assert_array_equal(group[idx],group)
        z=np.stack([np.load(raw(164,s,m,sp))['z'] for m in CODES],axis=2)
        original=np.stack([np.load(raw(164,s,m,sp))['sum_nll'] for m in CODES],axis=2)
        x,a=replay(g,ref,actor,sp)
        def check(jx):
            return np.concatenate([np.asarray(rescore(net,x[jx[i:i+64]],a['length'][jx[i:i+64]],z[i:i+64]))
                                    for i in range(0,N,64)])
        np.testing.assert_allclose(check(np.arange(N)),original,rtol=5.e-5,atol=.0001)
        new=check(idx)
        np.savez_compressed(dest,idx=idx,total=new)
        dest.with_suffix('.sha').write_text(digest(dest))
        note('placebo',s,sp,(idx!=np.arange(N)).sum())
if __name__=='__main__':shuffle(int(sys.argv[1])%100)
