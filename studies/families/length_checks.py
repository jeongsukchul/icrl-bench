"""CPU invariants for the registered terminal-feedback and risk comparisons."""
import numpy as np
import torch
from length_route import K, D, context, observe, Estimator, world, hot
from length_spec import FITS, LENS
from length_risk import bracket


def test_causal_prefix():
    torch.manual_seed(42)
    x = torch.randn(5,K,D)
    _,v,m = context(5)
    k = torch.tensor([0,1,7,16,19])
    other = x.clone()
    other[torch.arange(K)[None] >= k[:,None]] = 100.
    for name in FITS[:-1]:
        net=Estimator(name).eval()
        a=net.features(x,v,m,k)
        b=net.features(other,v,m,k)
        for f,g in zip(a,b):
            torch.testing.assert_close(f,g,atol=0,rtol=0)


def test_terminal_and_memory():
    state=context(3)
    z=torch.cat([hot(torch.zeros(3,dtype=torch.long)),torch.full((3,1),.25)],1)
    wind=torch.zeros(3,5)
    actions=torch.tensor([[0,1,0,0,0],[0,0,0,0,0],[0,0,0,0,0]])
    steer=torch.tensor([[.25]*5,[.1]*5,[.28]*5])
    r,c=observe(state,z,wind,actions,steer,0)
    assert r.tolist()==[False,False,True] and c.tolist()==[True,False,False]
    assert state[2].sum(1).tolist()==[0,3,4]
    # The recorded first success is an observed proxy, not the hidden y.
    torch.testing.assert_close(state[1][2,3],torch.tensor(.28))
    observe(state,z,wind,actions,torch.full_like(steer,.25),1)
    torch.testing.assert_close(state[1][2,3],torch.tensor(.28))
    assert state[2].sum(1).tolist()==[0,4,4]
    r,c=observe(context(3),z,wind,actions,steer,0,last=True)
    assert r.tolist()==[True,False,True] and not c.any()


def test_tapes_and_interpolation():
    z,w=world(12,7,75,.30)
    for length in LENS:
        z2,w2=world(12,7,length,.30)
        assert torch.equal(z,z2) and torch.equal(w[:,:,:length],w2)
    a,b,w,ok=bracket(np.array([[0,.1,.2],[0,.04,.08],[0,.15,.25]]))
    assert ok.tolist()==[True,False,True]
    np.testing.assert_allclose(w,[.5,1.,1.])


if __name__=='__main__':
    torch.set_num_threads(1)
    test_causal_prefix()
    test_terminal_and_memory()
    test_tapes_and_interpolation()
    print('Causal prefixes, terminal feedback, memory, wind tapes, risk interpolation passed')
