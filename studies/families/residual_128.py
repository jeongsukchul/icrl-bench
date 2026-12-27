"""JointC minus the action term or with its absolute-action replacement."""
from residual_spec import *
import decoder_spec as old
import sys
E=128
def guard(): check(E)
def file(e,s,v,h,step=2000):
    if v in ('Coord','Raw'):return old.file(e,s,v,h,step)
    assert v in NEW
    return modeldir(E,s)/(name(e,v,h)+('' if step==2000 else str(step))+'.msgpack')
def objective(arm,coord,event,absolute):
    return .5*coord+.25*event+.25*arm*absolute
if __name__=='__main__':
    from decoder_fit import run
    from decoder_probe import run_probe
    args=int(sys.argv[2]),int(sys.argv[1])%100,sys.modules[__name__]
    run(*args)
    run_probe(*args)
