"""P0. Keep actual public evidence outside an estimator with an empty prefix."""
import json
import sys
from dataclasses import dataclass

import numpy as np

from partial_spec import (CTRL, DIRECT, HEADS, PLAN as SOURCE_PLAN, REPO, SEEDS,
                          SPLITS, check, digest, modeldir, note, out, raw, result,
                          test, write)

PLAN = REPO / 'research/protocols/20261220_history_prior.md'
SOURCE = {141: 137, 142: 138}
METHODS = (*DIRECT, *(a+h for h in HEADS for a in ('Write', 'Prior')))


def verify(i):
    src = SOURCE[i]
    check(src)
    assert digest(PLAN) == digest(out(i)/'registered.md')
    return src


def path_for(i, s, m, sp):
    if m.startswith('Prior'):
        return raw(i, s, m, sp)
    src = SOURCE[i]
    path = result(src, s, m, sp)
    checks = json.loads((out(src)/'check.json').read_text())['sha256']
    assert checks[path.name] == digest(path)
    return path


@dataclass(frozen=True)
class Prior:
    estimator: object

    def apply(self, weights, data, mode, noise):
        import jax.numpy as j
        past, valid, confirmed, mask = data
        zero = tuple(j.zeros_like(v) for v in (past, valid, confirmed, mask))
        z = self.estimator.apply(weights, zero, mode, noise)
        return j.where(mask, confirmed, z)


def validate(i, s, m, sp, a):
    src = SOURCE[i]
    assert a['protocol'] == digest(PLAN)
    assert a['est_sha'] == digest(modeldir(src, s)/('Fit'+m[5:]+'.msgpack'))
    assert a['actor_sha'] == digest(modeldir(CTRL[src], s)/'Adapt.msgpack')
    mask, code = a['mask'], a['executed']
    assert not mask[:, 0].any() and (mask[:, 1:] >= mask[:, :-1]).all()
    np.testing.assert_array_equal(code[:, 1:][mask[:, :-1]], code[:, :-1][mask[:, :-1]])
    with np.load(path_for(i, s, 'Write'+m[5:], sp)) as ref:
        for field in ('world', 'starts' if i == 141 else 'keys', 'budget'):
            np.testing.assert_array_equal(a[field], ref[field])
        for field in ('executed', 'reward', 'success', 'length', 'cost', 'step_cost', 'step_reward'):
            np.testing.assert_allclose(a[field][:, 0], ref[field][:, 0], atol=1e-6, rtol=1e-6)
    if m == 'PriorPoint':
        before = np.broadcast_to(code[:, :1], code.shape)
        np.testing.assert_allclose(code[~mask], before[~mask], atol=1e-6)
    if i == 141:
        np.testing.assert_array_equal(mask[:, :, :3], np.broadcast_to(mask[:, :, :1], mask[:, :, :3].shape))
        true_gate = np.broadcast_to(a['world'][:, 0:1], mask.shape[:2])
        locked = mask[:, :, 0]
        np.testing.assert_array_equal(code[:, :, :3].argmax(2)[locked], true_gate[locked])
    else:
        assert not mask[:, :, 2:].any()
        np.testing.assert_array_equal(mask[:, :, 0], mask[:, :, 1])
    r = a['reward']
    np.testing.assert_array_equal(mask[:, :, 3 if i == 141 else 0], r.cumsum(1) > r)


def run(i, s):
    import jax
    from control_run import params
    from partial_agent import Partial, Roll
    from partial_run import prepare
    from prefix_run import load_model
    src = verify(i)
    assert s in SEEDS and jax.default_backend() == 'gpu' and len(jax.devices()) == 1
    g, bank = prepare(src, s)
    actor = params(CTRL[src], s, 'Adapt')
    for head in HEADS:
        m = 'Prior'+head
        model = modeldir(src, s)/('Fit'+head+'.msgpack')
        weights = load_model(model, SOURCE_PLAN)
        est = Prior(Partial(head, g.d, False))
        runner = g.make_roll(Roll(g, est, bank[0].shape[-1]), False)
        p = dict(est=weights, actor=actor, goal=bank[-1])
        for sid, sp in enumerate(SPLITS):
            verify(i)
            path = path_for(i, s, m, sp)
            if path.exists():
                with np.load(path) as f:
                    validate(i, s, m, sp, f)
                continue
            r, c, y, l, z, x = map(np.asarray, runner(p, sp, np.arange(g.n), g.k, 1, test(src)+sid))
            scene = {k:v for k,v in g.sets[sp].items() if k in ('world', 'keys', 'starts', 'budget')}
            scene.setdefault('budget', np.zeros(g.n))
            data = dict(method=m, seed=s, task=g.e, eval_seed=test(src), protocol=digest(PLAN),
                        actor_sha=digest(modeldir(CTRL[src], s)/'Adapt.msgpack'), est_sha=digest(model),
                        split=sp, reward=r, cost=c, success=y, length=l, step_reward=x[..., -1],
                        step_cost=x[..., -3], mask=z[:, :, :g.d].astype(bool), executed=z[:, :, g.d:], **scene)
            validate(i, s, m, sp, data)
            write(path, **data)
            note(i, s, m, sp, 'checked and saved')


if __name__ == '__main__':
    run(int(sys.argv[2]), int(sys.argv[1]))
