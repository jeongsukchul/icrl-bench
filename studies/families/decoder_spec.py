"""E126. Same context inputs, reconstruction target is the intervention."""
import itertools
import vae_spec as previous
from context_spec import (ROOT, REPO, TASK, HEADS, ES, SEEDS, SOURCES, SPLITS,
                          digest, modeldir, raw, out, write, note, name)
E=126
PLAN=REPO/'research/protocols/20261220_decoder_targets.md'
D=out(E)
CASES=('Coord','Var','Event','Act','Delta','Joint','JointC')
CODECS=CASES[1:]
def width(e,v):return previous.width(e,'VAE')
def models(e):return itertools.product(CASES,HEADS)
def file(e,s,v,h,step=2000):
    if v=='Raw':return previous.file(e,s,'Raw',h,step)
    if v=='Coord' and h!='Readout':return previous.file(e,s,'VAE',h,step)
    return modeldir(E,s)/(name(e,v,h)+('' if step==2000 else str(step))+'.msgpack')
def guard():
    assert digest(PLAN)==digest(D/'registered.md')
    previous.guard()
