import numpy as np
import scale_report_386 as r

def test_gate():
    keys=('FixedUnit','FixedMedian','GaussianVote')
    data={sp+'/GaussianMean-'+k:dict(mean=3.,lo=.1,hi=6.,seeds=[3.]*6) for sp in r.SPLITS for k in keys}
    assert r.decision(data).count('supported')==2
    data['OOD/GaussianMean-FixedMedian'].update(mean=1.,hi=2.)
    data['ID/GaussianMean-GaussianVote'].update(mean=-1.,lo=-2.)
    assert 'rejected' in r.decision(data) and r.decision(data).endswith('on hold')
    data['ID/GaussianMean-GaussianVote'].update(mean=-3.,lo=-4.,hi=-2.01)
    assert r.decision(data).count('rejected')==2

def test_tail():
    a=r.exact(np.array([[-2.],[0.],[2.]]),np.ones((3,1))*.1)
    np.testing.assert_array_equal(a.argmax(1),[0,6,12])
    assert a[0,0]>.999 and a[-1,-1]>.999
    a=r.exact(np.zeros((1,1)),np.ones((1,1))*2.)
    assert np.isclose(a[0,0],a[0,-1]) and a[0,0]>a[0,6]
    x=np.linspace(-1,1,13)
    np.testing.assert_array_equal(r.mode(x[:,None]),r.label(x))

def test_inputs():
    r.source.verify()
    old=set()
    for sp in ['train','ID','OOD']:
        with np.load(r.src.D/(sp+'.npz')) as a:old.update(map(tuple,a['q']))
    for sp in r.SPLITS:
        for i in (*range(312,321),363,364,365,385):
            with np.load(r.out(i)/(sp+'.npz')) as a:old.update(map(tuple,a['q']))
    for sp in r.SPLITS:
        qs={tuple(r.inputs(sp,i)[1]) for i in range(1024)}
        assert len(qs)==256 and not old.intersection(qs)
        old.update(qs)
    assert len(r.METHODS)==17
