"""Use the alternate inference and actor path with a frozen copy of the base policy."""
import E14
import numpy as np
import jax.numpy as j
from common import ROOT
from icrl_bench.learners.ppo.xland_joint import code

def substitution(params,arm,*args):
    assert arm in ('fm','direct_ip')
    return code(params,'fm',*args)

def main():
    # The change is confined to this one diagnostic process. mode 1 takes the alternative path.
    E14.code=substitution
    model,ha=E14.load(42,'fm')
    copy,hb=E14.load(42,'fm')
    assert ha==hb
    dev=E14.data(E14.SRC,'valid')
    with np.load(ROOT/'raw/E14-42-dev.npz') as f:
        results=[]
        for mode in (0,1):
            r,l,ok,h=map(np.asarray,E14.run(dev,f['world_key'],model,copy,f['noise'],j.int32(mode)))
            assert ok.all()
            np.testing.assert_array_equal(r,f['r'][0])
            np.testing.assert_array_equal(l,f['length'][0])
            results.append(h)
        np.testing.assert_array_equal(*results)
    print('A/A passed, alternate slot, E14 dev seed 42 256 tasks x 20 episodes')
if __name__=='__main__':main()
