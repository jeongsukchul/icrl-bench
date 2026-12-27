"""Check saved trajectories and exercise end-of-run formatting on an isolated fixture."""
import tempfile,contextlib,shutil,shape_publish
from unittest.mock import patch
import door_transfer_finish as f
from door_transfer import *
def main():
    ref={(v['seed'],v['method'],v['eval_seed']):v for v in json.loads(SOURCE.read_text())}
    n=0
    for s in SEEDS:
        for i in range(len(CASES)):
            for m in REFERENCE:f.checked(s,m,i,ref)
            for g in GENERATORS:
                if not path(s,g,i).exists():continue
                a=f.checked(s,g,i,ref)
                for rule in ('Zero','Verify'):
                    if not path(s,g+rule,i).exists():continue
                    b=f.checked(s,g+rule,i,ref)
                    f.confirm(a,b)
                    n+=1
    print(len(ref),'verified, paired new arms checked',n,flush=True)
    assert n>0
    cfg=meta()
    with tempfile.TemporaryDirectory() as t:
        root=Path(t);d=root/'reports/E241';d.mkdir(parents=True);(root/'raw').mkdir()
        shutil.copy(D/'manifest.json',d)
        def fixture(s,m,i,original):return dict(split=CASES[i][0],attempts=20,opening=0.,success=m.endswith('Verify'),trace=[[0,'a',0,'b','c']])
        class Mock:
            def glob(self,*a):return range(4140)
        with patch.multiple(f,ROOT=root,D=d,RAW=Mock(),meta=lambda:cfg,checked=fixture,log=lambda x:None),patch.object(shape_publish,'outdir',lambda x:d),open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            f.finish()
        assert len(json.loads((d/'entries.json').read_text()))==33 and 'transfer candidate for both generators' in (d/'draft.md').read_text()
        assert 'GMM4Verify' in (d/'episodes.md').read_text()
    print('isolated report checks passed')
if __name__=='__main__':main()
