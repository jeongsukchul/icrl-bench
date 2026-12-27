"""Offline E235 integrity checks. Does not load evaluation outcomes into training."""
import tempfile,shutil
from unittest.mock import patch
import door_finish as d
from door_student import *
import shape_publish
def main():
    assert len(set(CASES))==230 and len(set(DATA['test']))==34
    assert len({o.split('_')[0] for o in DATA['test']})==6
    assert len({o.rsplit('_',1)[0] for o in DATA['test']})==11
    assert len({R.parse_obj_id(o) for o in DATA['test']})==24
    assert len({R.parse_obj_id(o) for o in TRAIN})==104
    for f in RAW.glob('*.json'):
        name,s,i=f.stem.split('-')
        d.check(name,int(s),int(i))
    x,h,n,a,z=inputs(42,['shared0'])
    ix=int(torch.where(n==2)[0][0])
    for name in METHODS[:-1]:
        net=make(name).eval()
        v=loss(net,name,(x,h,n,a,z))
        assert torch.isfinite(v)
        g=h[ix:ix+1].clone()
        extra=(z[ix:ix+1],torch.zeros(1,1)) if name=='FM' else ()
        before=net(x[ix:ix+1],g,n[ix:ix+1],*extra)
        g[:,2:]+=1e3
        after=net(x[ix:ix+1],g,n[ix:ix+1],*extra)
        assert torch.equal(before,after)
    ctrl=make('Controller')
    fm=make('FM')
    initial=[x[0].numpy(),h[0].numpy(),0]
    one=Actor('FM',fm,ctrl)
    two=Actor('FMVerify',fm,ctrl,make('Evidence'))
    torch.manual_seed(235);u=one(*initial)
    torch.manual_seed(235);v=two(*initial)
    assert np.array_equal(u,v)
    assert d.paired(np.zeros((3,170)))[0]=='stop the practical improvement hypothesis'
    assert d.paired(np.ones((3,170)))[0]=='candidate for follow-up independent validation'
    # Exercise rendering against a temporary fixture only. No W&B or notification calls.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);out=root/'reports/E235';out.mkdir(parents=True)
        (root/'raw').mkdir()
        for f in ['manifest.json','registered.md']:shutil.copy(D/f,out/f)
        def mock(name,s,i):
            return dict(split=CASES[i][0],attempts=20,success=False,opening=0.)
        class Files:
            @staticmethod
            def glob(pattern):return range(6210)
        with patch.multiple(d,D=out,RAW=Files(),ROOT=root,check=mock,training=lambda:[]),patch.object(shape_publish,'outdir',lambda e:out),open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            assert d.finish()[0]=='stop the practical improvement hypothesis'
            assert len(json.loads((out/'entries.json').read_text()))==27
            assert 'FMVerify' in (out/'episodes.md').read_text()
    print('PASS assets, available trials, causal mask, finite losses, common initial FM action, cluster rule, isolated report fixture')
if __name__=='__main__':main()
