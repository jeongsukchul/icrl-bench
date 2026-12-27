import sys
from parity_world import *
from prefix_run import archive
from parity_spec import check
def test(i):
    check(i)
    g=make(i,42)
    assert g.target().shape==(g.ntrain,g.d)
    assert all(len(g.sets[sp]['world'])==g.n for sp in splits(i))
    if i in (178,179,189,190,191):
        if i in (178,179):
            x,q,y,z,start,end=archive(g)
            print(i,x.shape,q.shape,g.sets['train']['world'].shape)
            assert q.shape[-1]==(45 if i==179 else 27)
            num=np.rint(q[:,:,26]*20).astype(int)
            assert all(np.all(((num==k)&(np.arange(q.shape[1])<end[:,None])).any(1)) for k in range(g.k))
        else:
            x,q,y,v=g.make_roll(None,True,True)(None,'train',np.arange(2),g.k,0,42)
            assert v.reshape(2,g.k,g.h).any(2).all()
    if i==193:
        data=archive(g)
        assert data[0].shape[:2]==(45,5000)
    if i==194:
        data=archive(g)
        assert data[0].shape[:2]==(80,800)
    if i==192:
        x,q,y,v=g.make_roll(None,True,True)(None,'train',np.arange(2),g.k,0,42)
        assert v.all()
    print(i,'passed',g.ntrain,g.n,flush=True)
if __name__=='__main__':test(int(sys.argv[1]))
