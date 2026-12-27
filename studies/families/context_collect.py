"""Cache matched public DarkPoint histories once for all frozen estimators."""
import os
import numpy as np
from context_probe import setup,collect,Game,Agent,teacher_code
from context_spec import *
import jax
import jax.numpy as j

def cache(s,sp,src):return out(E)/f'{s}_{sp}_{src}.npz'

def main():
    guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(80,42)
    setup(g)
    runner=g.make_roll(Agent('DPT',g.d,g.a,True,g.k*g.h),True)
    from commit_direct import dark_teacher
    for s in SEEDS:
        # The public actors differ by seed. Teacher labels are discarded in collect.
        g.s=s
        _,g.ctrl,cfg=dark_teacher(s)
        assert cfg.latent_dim==g.cfg.latent_dim and cfg.context_mode==g.cfg.context_mode
        for sp in SPLITS:
            if os.environ.get("E124_SPLIT",sp)!=sp:continue
            c=g.sets[sp]['world'].reshape(g.n,18)/1.5
            ref=np.asarray(teacher_code(g,None,j.asarray(c,j.float32)))
            for src in SOURCES:
                guard()
                dest=cache(s,sp,src)
                if dest.exists():continue
                seq,info=collect(g,runner,src,sp)
                write(dest,seq=seq,ref=ref,protocol=digest(PLAN),seed=s,es=ES,**info)
                note('cached',s,sp,src,len(seq))
if __name__=='__main__':main()
