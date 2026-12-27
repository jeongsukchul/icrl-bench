from car import *
from flax.serialization import from_bytes
seed=int(sys.argv[1])
setup()
d=ROOT/'models'/f'E25-{seed}'/'teacher'
pr=json.loads((d/'progress.json').read_text())
cfg=m.teacher.TaskSettings(**json.loads((d/'config.json').read_text())['settings'])
p=GoalOnly('safecar',1,75)
pp=m.teacher.initialize(m.key(seed,11),cfg)
policy,_=from_bytes((pp,m.teacher.make_optimizer(cfg).init(pp)),(d/pr['checkpoint']).read_bytes())
assert all(np.isfinite(v).all() for v in jax.tree.leaves(policy))
note('start replay',seed,pr['round'])
x,b,q=p.scenarios(seed,20,256,'train',pr['round'])
batch,ev=p.teacher_collector(cfg)(policy,x,b,q,m.key(seed,21,pr['round']))
for name,vals in [('batch',batch),('events',ev),('targets',m.teacher.make_targets(cfg)(batch))]:
 for field,v in vals._asdict().items():
    v=np.array(v)
    fail=np.argwhere(~np.isfinite(v))
    if len(fail):note(name,field,'nonfinite',len(fail),'first',fail[0], 'affected lanes',np.unique(fail[:,1])[:10])
    if field=='token':
        if len(fail):
            t,i=fail[0,:2]; note('layout',x[i],'token before issue',v[max(0,t-1),i], 'at time',v[t,i])
        note('maximum finite',np.nanmax(abs(np.where(np.isfinite(v),v,0))))
note('replay end')
