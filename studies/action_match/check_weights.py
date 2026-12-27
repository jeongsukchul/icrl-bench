import importlib.metadata
from settings import *
integrity()
record={}
for s in SEEDS:
    weights=INTER/'estimator'
    teacher=sha(weights/'inputs'/f'goal_s{s}'/'policy.msgpack')
    adapters=[sha(INTER/'out'/f'inference_{s}'/k/'models'/k/'model.msgpack') for k in ('gaussian','fm')]
    with np.load(OLD/'raw'/f'E20-{s}-ID-201.npz') as old:
        assert teacher==str(old['teacher'])
        np.testing.assert_array_equal(adapters,old['adapters'])
    record[s]=[teacher,*adapters]
store(ROOT/'checks/weights.json',dict(weights=record,versions={k:importlib.metadata.version(k) for k in ['jax','jaxlib','numpy','flax']}))
print('Matched E20 weight identities',list(record))
