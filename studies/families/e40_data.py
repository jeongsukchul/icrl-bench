"""Exact single-decision benchmark. No simulator or privileged goal input."""
import numpy as np

ES = 2026122440
RULES = ('Uniform','Weighted','Repeat')
METHODS = ('Clock','Count','Exact','History','VAE','Swap','Posterior')
SEEDS = (42,43,44)
CELL = np.arange(16)


def counts(x):
    return (x[...,None] == CELL).sum(-2)


def prior(r):
    return np.where((r[...,None] != 0) & (CELL % 8 < 4), 3., 1.)


def posterior(x,r):
    w = prior(r) * np.where(r[...,None] == 2, .4, 0.) ** counts(x)
    return w / w.sum(-1,keepdims=True)


def signatures(x,r):
    return np.c_[r, counts(x)].astype('uint8').view('S17').ravel()


def cases():
    g = np.random.default_rng(ES)
    histories = []
    for rule in range(3):
        seen = set()
        while len(seen) < 128:
            if rule == 0:
                a = np.r_[g.choice(8,6,False), 8+g.choice(8,2,False)]
            elif rule == 1:
                a = np.r_[g.choice(4,3,False),4+g.integers(4),8+g.integers(4),12+g.choice(4,3,False)]
            else:
                a = np.repeat(4*np.arange(4)+g.integers(4,size=4),[3,1,1,3])
            key = tuple(sorted(a))
            if key in seen:
                continue
            seen.add(key)
            g.shuffle(a)
            histories.extend((a,a^8))
    x = np.stack(histories)
    # Within-pair order is identical after side reflection.
    first = g.integers(2,size=(len(x)//2,1))
    even = x[::2]
    order = np.argsort((even//8)!=first,axis=1,kind='stable')
    block = np.take_along_axis(even,order,axis=1)
    y = np.stack([block,block^8],1).reshape(x.shape)
    return np.stack([x,y]), np.repeat(np.arange(3),256)


def training(seed,test,rtest):
    g = np.random.default_rng(seed)
    r = g.integers(3,size=35000)
    x = g.integers(16,size=(len(r),8))
    keep = ~np.isin(signatures(x,r),signatures(test,rtest))
    x,r = x[keep][:32768],r[keep][:32768]
    assert len(x)==32768
    w = prior(r)
    goal = (g.random((len(x),1))*w.sum(1,keepdims=True) >= w.cumsum(1)).sum(1)
    hit = (x==goal[:,None]) & (g.random(x.shape)<np.where(r==2,.6,1)[:,None])
    left = posterior(x,r)[:,:8].sum(1)
    label = np.where(np.isclose(left,.5),.5,left<.5)
    return x,r,hit,label


def features(x,r,hit):
    return np.concatenate([np.eye(16)[x], (x//8)[...,None], hit[...,None],
                           np.eye(3)[r][:,None,:].repeat(8,1),
                           np.take_along_axis(prior(r),x,1)[...,None]/3],-1).astype('f')


def check():
    (x,y),r = cases()
    assert np.array_equal(np.sort(x),np.sort(y))
    assert np.array_equal(x[::2]^8,x[1::2])
    assert len(np.unique(signatures(x,r)))==len(x)
    p = posterior(x,r)[:,:8].sum(-1)
    np.testing.assert_allclose(p[::2]+p[1::2],1)
    # Independent manual mass totals per side after the eight failures.
    np.testing.assert_allclose(p[::2].reshape(3,-1).mean(1),
                               [.25,6/16,(12+3*.4**3+.4)/(24+4*(.4**3+.4))])
    score = np.maximum(p,1-p).reshape(3,-1).mean(1)
    print('Exact',score,'Count',[.75,.5,.5])
    assert np.all(score[1:]>.51)


if __name__=='__main__':
    check()
