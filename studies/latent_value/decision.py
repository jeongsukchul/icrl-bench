"""E17. Exact finite DP with the conditional law of upcoming axes, never their realization."""
from collections import Counter,defaultdict
from itertools import permutations,product
import numpy as np
from scipy.special import softmax
from scipy.sparse import csr_matrix
from paths import A,SEEDS,SPLITS,ES,S,raw,save,sha,HERE

METHODS=('stay','always','random25','disagree25','reward25','info25','future25','qstar25','qpi25')

def schedules(split):
    law=defaultdict(Counter)
    perms=list(permutations(range(3)))
    for a,b,c,last in product(perms,perms,perms,range(3)):
        order=a+b+c+(last,)
        cases=[order] if split=='ID' else [tuple(x for axis in perm for x in order if x==axis) for perm in perms]
        for seq in cases:
            for k in range(6,10):
                law[seq[:k]][seq[k]]+=1
    return {s:{x:c/sum(cnt.values()) for x,c in cnt.items()} for s,cnt in law.items()}

def operators(tab):
    n=len(tab['mask'])
    weights=tab['mask']/tab['mask'].sum(-1,keepdims=True)
    r=np.einsum('ns,sxa->xna',weights,tab['r'])
    p=np.einsum('ns,sxao->xnao',weights,np.eye(8)[tab['t']])
    h=-(p*np.log2(np.maximum(p,1.e-30))).sum(-1)
    ops=[]
    for x in range(3):
        child=tab['nxt'][:,x].reshape(-1,8)
        valid=child>=0
        assert np.array_equal(valid,p[x].reshape(-1,8)>0)
        ix=np.where(valid)[0]
        matrix=csr_matrix((p[x].reshape(-1,8)[valid],(ix,child[valid])),shape=(6*n,n))
        np.testing.assert_allclose(matrix@np.ones(n),1.)
        ops.append(matrix)
    return r,h,ops

def values(prefix,law,ops,r,logit):
    # Columns are optimal, then one column for each fixed policy/noise bank.
    n,m=r.shape[1],len(logit)
    def backup(x,v):
        return (ops[x]@v).reshape(n,6,m+1)+r[x,:,:,None]
    def solve(s):
        v=np.zeros((n,m+1))
        if len(s)==10:return v
        for axis,prob in law[s].items():
            q=backup(axis,solve(s+(axis,)))
            v[:,0]+=prob*q[:,:,0].max(1)
            for i,arr in enumerate(logit):
                pi=softmax(arr[len(s)-5,:,axis].astype(float),axis=-1)
                v[:,i+1]+=prob*(q[:,:,i+1]*pi).sum(-1)
        return v
    q=backup(prefix[-1],solve(prefix))
    assert np.all(q[:,:,:1]+1.e-7>=q[:,:,1:])
    assert q.max()<=75.000001 and q.min()>=-5.000001
    return q

def top(x):
    v=x.round(10)
    k=len(x)//4
    cutoff=np.sort(v)[-k]
    ties=v==cutoff
    p=(v>cutoff).astype(float)
    p[ties]=(k-p.sum())/ties.sum()
    return p,ties.sum()

def scores(tab,z,logits,law,ops,r,h):
    actions=z['action']
    idx=z['index']
    axes=z['order'].repeat(48,axis=0)
    truth=z['world']
    assert np.array_equal(truth,np.tile(np.arange(48),32))
    nxt=tab['nxt'][idx,axes,actions,z['outcome']]
    np.testing.assert_array_equal(nxt[:,:,:-1],idx[:,:,1:])
    np.testing.assert_array_equal(tab['r'][truth[:,None],axes,actions],z['r'])
    np.testing.assert_array_equal(tab['t'][truth[:,None],axes,actions],z['outcome'])
    assert np.all(idx[:,:,0]==tab['init'][-1,0]) and np.all(idx[0,:,:6]==idx[1,:,:6])
    q=np.zeros((len(truth),6,2))
    for rep,order in enumerate(z['order']):
        sl=slice(rep*48,rep*48+48)
        ids=idx[0,sl,5]
        for i in np.unique(ids):
            np.testing.assert_array_equal(ids==i,tab['mask'][i])
            assert (np.ptp(actions[:,sl,5][:,ids==i],axis=1)==0).all()
        q[sl]=values(tuple(order[:6]),law,ops,r,[logits[rep]])[ids]
    aa,bb=actions[:,:,5]
    xx=axes[:,5]
    ii=idx[0,:,5]
    def diff(v):
        rows=np.arange(len(aa))
        return v[rows,bb]-v[rows,aa]
    dr=diff(r[xx,ii])
    dh=diff(h[xx,ii])
    dq,dpi=diff(q).T
    scores=np.stack([dr,dh,dq-dr,dq,dpi])
    prior,counts=zip(*(top(v) for v in scores))
    y=np.ones(len(aa))
    prob=np.stack([0*y,y,.25*y,top((aa!=bb).astype(float))[0],*prior])
    np.testing.assert_allclose(prob.mean(1),[0.,1.]+[.25]*7)
    # Coupled worlds: within each repeat, realized immediate and posterior mean must agree.
    actual=z['r'][0,:,5]+prob*(z['r'][1,:,5]-z['r'][0,:,5])
    expected=r[xx,ii,aa]+prob*dr
    np.testing.assert_allclose(actual.reshape(len(prob),32,48).mean(-1),expected.reshape(len(prob),32,48).mean(-1),atol=1.e-8)
    return dict(prob=prob,ties=counts,scores=scores,q=q,disagree=aa!=bb,methods=METHODS)

def run():
    control=A/'alchemy_p9_1216/control.npz'
    tab=dict(np.load(control))
    r,h,ops=operators(tab)
    for split in SPLITS:
        law=schedules(split)
        anchor=None
        for seed in SEEDS['E17']:
            f=raw('E17',seed,split)
            z=dict(np.load(f))
            assert z['source']==sha(HERE/'branches.py') and z['engine']==sha(S/'E15.py')
            assert z['eval_seed']==ES['E17'] and z['seed']==seed and z['split']==split
            if anchor is not None:
                for k in ('order','world','gumbel','noise'): np.testing.assert_array_equal(z[k],anchor[k])
            anchor=z
            log=raw('E17',seed,'logits')
            with np.load(log) as l:
                np.testing.assert_array_equal(l['noise'],z['noise'])
                assert l['source']==sha(HERE/'policy.py')
                data=scores(tab,z,l['logits'],law,ops,r,h)
            save(raw('E17',seed,split,'dp'),**data,input_sha=sha(f),source=sha(__file__),logits=sha(log),table=sha(control))
            print('verified',split,seed,flush=True)
if __name__=='__main__':run()
