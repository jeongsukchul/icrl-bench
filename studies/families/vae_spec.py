"""E125. The representation is fitted on the training contexts only."""
import itertools
from context_spec import (ROOT,REPO,TASK,HEADS,ES,SEEDS,SOURCES,SPLITS,
                          digest,modeldir,raw,out,write,note,name)
from context_spec import file as original
E=125
PLAN=REPO/'research/protocols/20261220_context_vae.md'
D=out(E)
CASES=('Raw','Std','AE','VAE','PCA','SmallVAE')
CODECS=('AE','VAE','SmallVAE')
def width(e,v):return {80:8,81:2}[e] if v in ('PCA','SmallVAE') else {80:18,81:4}[e]
def models(e):return itertools.product(CASES,HEADS)
def file(e,s,v,h,step=2000):
    if v=='Raw':return original(e,s,'Full',h,step)
    return modeldir(E,s)/(name(e,v,h)+('' if step==2000 else str(step))+'.msgpack')
def guard():
    assert digest(PLAN)==digest(D/'registered.md')
    for folder in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((folder/f).exists() for f in ('STOP','PAUSE')):raise SystemExit(8)
