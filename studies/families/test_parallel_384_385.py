import numpy as np
import support_rules_384 as r
import guided_report_385 as g

def test_replay():
    start=np.zeros((1,1,1,2),int)
    a=np.array([[[[0,4]]]],'u1')
    ix=np.array([[[[1,8]]]],'u1')
    c=np.array([[[[[1,0,2],[0,1,2]]]]],'u1')
    assert r.replay(10,start,np.array([[1,0]]),a,a>=0,c,ix,0).item()==1
    with np.testing.assert_raises(AssertionError):
        r.replay(10,start,np.array([[1,0]]),a,a>0,c,ix,0)

def test_gates():
    row=dict(mean=4.,lo=1.,hi=5.,seeds=[2.]*3)
    keys={r.PRIMARY+'/'+k:row.copy() for k in ('hit','score')}
    for m in (*r.KINDS,'Uniform'):keys['FM8Rank-'+m+'Rank/score']=row
    v={'Hard':dict(ID=keys,OOD=keys)}
    assert r.verdict(v).endswith('supported')
    keys[r.PRIMARY+'/hit'].update(mean=.1,hi=1.8)
    assert 'not met' in r.verdict(v)
    z={sp+'/Guided-'+m:row.copy() for sp in g.SPLITS for m in g.METHODS}
    assert g.decision(z).startswith('supported')
    z['OOD/Guided-Random']['lo']=-1
    assert g.decision(z).startswith('on hold')
    z['OOD/Guided-Joint']['hi']=2
    assert g.decision(z).startswith('rejected')

def test_signed():
    x=np.ones((2048,32),np.float32)
    b=dict(signs=-x,FM_grad=x,Joint_grad=-x,FM_samples=x,Joint_samples=0*x,Separate_samples=.9*x,
           Reverse_samples=-.1*x,Random_samples=-.1*x,Guided_samples=.1*x)
    g.verify_samples(b)
    b['Guided_samples']=-.1*x
    with np.testing.assert_raises(AssertionError):g.verify_samples(b)
