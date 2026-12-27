"""CPU regressions for legacy checkpoints and unseen goal isolation."""
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from prefix_physics import reach
from prefix_world import Game
from reacher10 import world

def test_reacher():
    import mujoco
    mj=Path(mujoco.__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        for e in (86,87):
            w=Game(e,42).env['train']
            lib=Path(tmp)/f'reacher{w.d}.so'
            subprocess.run(['gcc','-shared','-fPIC','-O3',f'-DCOUNT={w.d//2}',
                '-I'+str(mj/'include'),str(Path(__file__).with_name('prefix_reach.c')),
                str(next(mj.glob('libmujoco.so.*'))),'-lm','-o',lib],check=True)
            before=reach(w,np.arange(4),0,300)
            q,a=next(before)
            w.library=lib
            after=reach(w,np.arange(4),0,300)
            for t in range(300):
                if t:q,a=next(before)
                qq,aa=next(after)
                assert q.shape==(4,15)
                np.testing.assert_allclose(q,qq,atol=1e-7)
                np.testing.assert_allclose(a,aa,atol=1e-7)
                for v,b in zip(before.send(a),after.send(a)):np.testing.assert_allclose(v,b,atol=1e-7)
            before.close();after.close()
            print('compatible',e)
    w=world('train',300)
    w.starts[1]=w.starts[0]
    w.task[1,0]=w.task[0,0]
    it=reach(w,np.arange(2),0,300)
    for t in range(300):
        q,a=next(it)
        np.testing.assert_array_equal(q[0],q[1])
        if q[0,5]>0:break
        np.testing.assert_array_equal(a[0],a[1])
        it.send(a)
    assert q[0,5]>0 and np.any(a[0]!=a[1])
    it.close()
    print('future goals hidden')
if __name__=='__main__':test_reacher()
