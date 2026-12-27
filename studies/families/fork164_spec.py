"""E164 matched XLand prefixes."""
from event_spec import (REPO,ROOT,SEEDS,SPLITS,DIRECT,modeldir,raw,out,write,note,digest,
                        guard as previous,PLAN as NET_PLAN, OLD as EST_PLAN)
import numpy as np
PLAN=REPO/'research/protocols/20261221_xland_fork.md'
D=out(164)
N,K,H,R=256,20,243,4
ES=2026123163
NEW=2026123164
CODES=('Truth','Wrong','FM','Project','Selected','SelectedProject')
METHODS=CODES+DIRECT

def guard(s):
    previous(163)
    assert s in SEEDS and digest(PLAN)==digest(D/'registered.md')
def anchor(s,sp):
    path=raw(163,s,'FMN64SumNLL',sp)
    assert digest(path)==path.with_suffix('.sha').read_text()
    with np.load(path) as f:
        assert f['protocol']==digest(NET_PLAN) and f['eval_seed']==ES
        return dict(f)
def save(s,m,sp,**data):
    dest=raw(164,s,m,sp)
    assert not dest.exists()
    assert all(np.isfinite(v).all() for v in data.values())
    assert data['reward'].shape==data['length'].shape==(N,K,R)
    assert np.all((data['length']>0)&(data['length']<=H))
    write(dest,method=m,seed=s,split=sp,protocol=digest(PLAN),eval_seed=ES,**data)
    dest.with_suffix('.sha').write_text(digest(dest))
    note(m,s,sp,'saved')
