"""Latent arms trained on their own online rollouts, in the benchmark's matched-label suite.

The suite trains only the ASTEROID baseline on histories its own student collects; the latent arms (Point, Gaussian,
GMM4, FM) learn from a fixed expert archive. Here every arm uses the suite's unchanged online trainer: same tasks per
stage, same labels, 4,000 updates, same evaluation worlds and seeds. ASTEROIDRe repeats the baseline as a control.
The benchmark modules in studies/families are imported; everything is written under OWN_OUT, outside the checkout.
"""
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

OUT = Path(os.environ["OWN_OUT"])
ARMS = {"ASTEROIDRe": "ASTEROID", "PointOwn": "Point", "GaussianOwn": "Gaussian", "GMM4Own": "GMM4", "FMOwn": "FM",
        "VariBADOwn": "Gaussian",
        # Z arms: the policy reads the current observation and the estimated code only, not the history memory.
        "PointZ": "Point", "GaussianZ": "Gaussian", "GMM4Z": "GMM4", "FMZ": "FM", "VariBADZ": "Gaussian",
        # VB arms: the supervised estimator of the true code plus a second, VariBAD-style learned code. The policy
        # reads both as separate tokens. Own reads the history memory as well, Z does not.
        "PointVBOwn": "Point", "GMM4VBOwn": "GMM4", "FMVBOwn": "FM", "PointVBZ": "Point", "GMM4VBZ": "GMM4", "FMVBZ": "FM",
        # Controls for why the policy leans less on a sampled code: MSE estimate with added noise of s.d. NOISE at the
        # policy input (training and evaluation), and FM integrated from a zero start (one deterministic output).
        "PointNoiseOwn": "Point", "PointNoiseZ": "Point", "FMFixOwn": "FM", "FMFixZ": "FM",
        # Joint arms: one transformer trunk; its output feeds both the code head and the action head, and the action
        # head reads the code back in.
        "JointPoint": "Point", "JointGaussian": "Gaussian", "JointFM": "FM",
        # Bottleneck variants of the shared trunk: the action head no longer receives the trunk output f.
        # JointZ*: current observation + z only. JointB*: observation + z + a d-dimensional learned code read from f
        # (trained by the action loss).
        "JointZPoint": "Point", "JointZFM": "FM", "JointBPoint": "Point", "JointBFM": "FM"}
class _Arms(dict):
    def __missing__(self, arm):  # "PointZ@u4,d1" is PointZ trained with knobs (see own_train.py)
        return self[arm.split("@")[0]]


ARMS = _Arms(ARMS)
NOISE = 0.3  # about the per-dimension spread of FM samples on HiddenRoute (0.22 to 0.32)


def control(ag, arm):
    import jax
    import jax.numpy as j
    assert not ag.alchemy
    scale = NOISE if arm.startswith("PointNoise") else 0.

    def logits(p, mem, mask, q, rng):
        z = ag.est.apply(p["est"], mem, mask, rng, noise=j.zeros((len(q), 1, ag.d)))
        z = jax.lax.stop_gradient(z + scale * jax.random.normal(rng, z.shape))
        return ag.policy.apply(p["policy"], mem, mask, q, z), z
    ag.logits = logits


def blind(ag):
    """Replace the policy by one with no read of the history memory. All history information must pass through z."""
    import jax.numpy as j
    from flax import linen as nn

    class CodeOnly(nn.Module):
        actions: int
        continuous: bool

        @nn.compact
        def __call__(self, mem, mask, q, z):
            h = nn.Dense(32)(q)[:, None]
            h = h + nn.MultiHeadDotProductAttention(2)(h, j.concatenate((nn.Dense(32)(z), h), 1))
            for _ in range(2):
                h = h + nn.Dense(32)(nn.gelu(nn.Dense(96)(nn.LayerNorm()(h))))
            a = nn.Dense(self.actions)(nn.LayerNorm()(h[:, 0]))
            return j.tanh(a) if self.continuous else a
    ag.policy = CodeOnly(ag.policy.actions, ag.policy.continuous)

BETA = 0.01  # weight of the KL term in the VariBAD objective; a setting, not tuned


def varibad(g, ag, tok, cut):
    """VariBAD-style latent: the same Gaussian posterior over z as the Gaussian arm and the same policy input (one
    posterior sample), but z is never regressed on the true task code. It is trained to decode, from z and each
    step's query and action, that step's outcome fields (next observation, cost, done, reward) for every step of the
    trajectory, past and future, with a KL term to a standard normal prior."""
    import jax
    import jax.numpy as j
    from flax import linen as nn
    from prefix_model import Read

    class Decoded(nn.Module):
        d: int

        def setup(self):
            self.slots = self.param("query", nn.initializers.normal(.1), (1, 4, 32))
            self.read = Read()
            self.net = nn.Sequential([nn.Dense(96), nn.silu, nn.Dense(96), nn.silu, nn.Dense(2 * self.d)])
            self.dec = nn.Sequential([nn.Dense(96), nn.silu, nn.Dense(96), nn.silu, nn.Dense(tok - cut)])

        def post(self, mem, mask):
            h = self.read(j.broadcast_to(self.slots, (len(mem), 4, 32)), mem, mask)
            mu, ls = j.split(self.net(h.reshape(len(mem), -1)), 2, -1)
            return mu, j.clip(ls, -4, 1)

        def __call__(self, mem, mask, key, count=1, target=None, noise=None, x=None):
            mu, ls = self.post(mem, mask)
            if target is not None:  # the trainer's supervised slot: unused here, but it must create every parameter
                self.dec(j.zeros((1, cut + self.d)))
                return j.float32(0)
            return mu[:, None] + j.exp(ls[:, None]) * noise

        def elbo(self, mem, mask, x, key):
            mu, ls = self.post(mem, mask)
            z = mu + j.exp(ls) * jax.random.normal(key, mu.shape)
            valid = j.abs(x).sum(-1) > 0
            pred = self.dec(j.concatenate((x[..., :cut], j.broadcast_to(z[:, None], (*x.shape[:2], self.d))), -1))
            rec = (j.square(pred - x[..., cut:]).mean(-1) * valid).sum() / j.maximum(valid.sum(), 1)
            return rec + BETA * .5 * (mu**2 + j.exp(2 * ls) - 1 - 2 * ls).mean()

    ag.est = Decoded(g.d)
    ag.event_loss = lambda p, mem, mask, x: ag.est.apply(
        p["est"], mem, mask, x, jax.random.fold_in(jax.random.PRNGKey(7), mask.sum().astype(j.int32)), method=Decoded.elbo)


def hybrid(g, ag, tok, cut, read):
    """Two codes. The first is the arm's own estimator (Point, GMM4 or FM), trained on the true task code exactly as
    before. The second is a Gaussian posterior trained only to decode each step's outcome fields, with a KL term
    (the VariBAD objective of varibad()). The estimator returns both, shape (n, 2, d); the policy projects each with
    its own layer. With read=False the policy has no read of the history memory."""
    import jax
    import jax.numpy as j
    from flax import linen as nn
    from parity_run import Mixture
    from prefix_model import Estimator, Read
    kind, d = ag.kind, g.d

    class Both(nn.Module):
        def setup(self):
            self.true = Mixture(d) if kind == "GMM4" else Estimator(kind, d)
            self.slots = self.param("query", nn.initializers.normal(.1), (1, 4, 32))
            self.read = Read()
            self.net = nn.Sequential([nn.Dense(96), nn.silu, nn.Dense(96), nn.silu, nn.Dense(2 * d)])
            self.dec = nn.Sequential([nn.Dense(96), nn.silu, nn.Dense(96), nn.silu, nn.Dense(tok - cut)])

        def post(self, mem, mask):
            h = self.read(j.broadcast_to(self.slots, (len(mem), 4, 32)), mem, mask)
            mu, ls = j.split(self.net(h.reshape(len(mem), -1)), 2, -1)
            return mu, j.clip(ls, -4, 1)

        def __call__(self, mem, mask, key, count=1, target=None, noise=None, x=None):
            mu, ls = self.post(mem, mask)
            if target is not None:  # supervised slot: the true-code loss; also creates every parameter
                self.dec(j.zeros((1, cut + d)))
                return self.true(mem, mask, key, target=target)
            first = self.true(mem, mask, key) if kind == "GMM4" else self.true(mem, mask, key, noise=noise)
            second = mu + j.exp(ls) * jax.random.normal(jax.random.fold_in(key, 1), mu.shape)
            return j.concatenate((first, second[:, None]), 1)

        def elbo(self, mem, mask, x, key):
            mu, ls = self.post(mem, mask)
            z = mu + j.exp(ls) * jax.random.normal(key, mu.shape)
            valid = j.abs(x).sum(-1) > 0
            pred = self.dec(j.concatenate((x[..., :cut], j.broadcast_to(z[:, None], (*x.shape[:2], d))), -1))
            rec = (j.square(pred - x[..., cut:]).mean(-1) * valid).sum() / j.maximum(valid.sum(), 1)
            return rec + BETA * .5 * (mu**2 + j.exp(2 * ls) - 1 - 2 * ls).mean()

    class Two(nn.Module):
        actions: int
        continuous: bool

        @nn.compact
        def __call__(self, mem, mask, q, z):  # z is (n, 2, d); at initialisation (1, 1, d), which sizes both layers
            h = nn.Dense(32)(q)[:, None]
            codes = j.concatenate((nn.Dense(32, name="true")(z[:, :1]), nn.Dense(32, name="learned")(z[:, -1:])), 1)
            h = h + nn.MultiHeadDotProductAttention(2)(h, j.concatenate((codes, h), 1))
            for _ in range(2):
                h = Read()(h, mem, mask) if read else h + nn.Dense(32)(nn.gelu(nn.Dense(96)(nn.LayerNorm()(h))))
            a = nn.Dense(self.actions)(nn.LayerNorm()(h[:, 0]))
            return j.tanh(a) if self.continuous else a

    ag.policy = Two(ag.policy.actions, ag.policy.continuous)
    ag.est = Both()
    ag.event_loss = lambda p, mem, mask, x: ag.est.apply(
        p["est"], mem, mask, x, jax.random.fold_in(jax.random.PRNGKey(7), mask.sum().astype(j.int32)), method=Both.elbo)


def joint(g, ag, width, neck=""):
    """One trunk for both outputs. The query reads the history memory through two Read layers (the same trunk as
    the suite's policy). From that single output f, a code head gives z (trained on the true task code with the arm's
    loss) and the action head takes f and z together. z enters the action head without gradient, as in the other
    arms, but the trunk is trained by both losses. ag.zero=True replaces z by zeros at the action head."""
    import jax
    import jax.numpy as j
    from flax import linen as nn
    from prefix_model import Read
    kind, d, actions, continuous = ag.kind, g.d, ag.policy.actions, ag.policy.continuous

    class Joint(nn.Module):
        def setup(self):
            self.query = nn.Dense(32)
            self.trunk = [Read(), Read()]
            self.net = nn.Sequential([nn.Dense(96), nn.silu, nn.Dense(96), nn.silu, nn.Dense(d if kind == "Point" else 2 * d)])
            self.inp, self.velocity, self.out = nn.Dense(32), Read(), nn.Dense(d)
            self.code, self.mix = nn.Dense(32), nn.MultiHeadDotProductAttention(2)
            self.obs, self.narrow, self.learned = nn.Dense(32), nn.Dense(d), nn.Dense(32)
            self.norm, self.wide, self.back, self.last, self.act = nn.LayerNorm(), nn.Dense(96), nn.Dense(32), nn.LayerNorm(), nn.Dense(actions)

        def flow(self, f, z, t):
            return self.out(self.velocity(self.inp(j.concatenate((z, t), -1)), f, j.ones(f.shape[:2], bool)))

        def __call__(self, mem, mask, q, key, target=None, zero=False):
            n = len(mem)
            f = self.query(q)[:, None]
            for layer in self.trunk:
                f = layer(f, mem, mask)
            pred = self.net(f[:, 0])
            noise = jax.random.normal(key, (n, 1, d))
            if kind == "Point":
                z, loss = pred[:, None], lambda: j.square(pred - target).mean()
            elif kind == "Gaussian":
                mu, ls = j.split(pred, 2, -1)
                ls = j.clip(ls, -4, 1)
                z, loss = mu[:, None] + j.exp(ls[:, None]) * noise, lambda: (ls + .5 * j.square((mu - target) * j.exp(-ls))).mean()
            else:
                def loss():
                    k, r = jax.random.split(key)
                    t, eps = jax.random.uniform(k, (n, 1, 1)), jax.random.normal(r, (n, 1, d))
                    v = target[:, None] - eps
                    return j.square(self.flow(f, eps + t * v, t) - v).mean()
                # with a target (training loss, initialisation) only the loss is used; sampling there would create
                # parameters inside the loop
                z = noise if target is not None else jax.lax.fori_loop(
                    0, 16, lambda i, z: z + self.flow(f, z, j.full((n, 1, 1), i / 16.)) / 16, noise)
            z = jax.lax.stop_gradient(j.zeros_like(z) if zero else z)
            if neck:  # the head starts from the observation; history reaches it only through z (and u for "B")
                h = self.obs(q)[:, None]
                tok = (self.code(z), self.learned(j.tanh(self.narrow(f))), h) if neck == "B" else (self.code(z), h)
                h = h + self.mix(h, j.concatenate(tok, 1))
            else:
                h = f + self.mix(f, j.concatenate((self.code(z), f), 1))
            h = h + self.back(nn.gelu(self.wide(self.norm(h))))
            a = self.act(self.last(h[:, 0]))
            a = j.tanh(a) if continuous else a
            return (a, z) if target is None else (loss(), a)

    class Null(nn.Module):  # the trainer needs a policy entry; the action head lives in Joint
        actions: int
        continuous: bool

        @nn.compact
        def __call__(self, mem, mask, q, z):
            return self.param("unused", nn.initializers.zeros, (1,))

    net = Joint()

    class Slot:  # the trainer's estimator slot: the code loss for the queries of the batch just passed to logits
        def init(self, key, mem, mask, k, target=None):
            return net.init(key, mem, mask, j.zeros((len(mem), width)), k, target=target)

        def apply(self, p, mem, mask, rng, target=None):
            return net.apply(p, mem, mask, ag.q, rng, target=target)[0]

    def logits(p, mem, mask, q, rng):
        ag.q = q
        a, z = net.apply(p["est"], mem, mask, q, rng, zero=ag.zero)
        if ag.alchemy:
            from official_env import mask as legal
            a = j.where(legal(q), a, -1e9)
        return a, z
    ag.policy, ag.est, ag.logits, ag.zero = Null(actions, continuous), Slot(), logits, False


def big_point(d):
    """Larger point estimator: 8 read slots, two read passes over the history memory, 256-wide head."""
    import jax.numpy as j
    from flax import linen as nn
    from prefix_model import Read

    class BigPoint(nn.Module):
        def setup(self):
            self.slots = self.param("query", nn.initializers.normal(.1), (1, 8, 32))
            self.read1, self.read2 = Read(), Read()
            self.net = nn.Sequential([nn.Dense(256), nn.silu, nn.Dense(256), nn.silu, nn.Dense(d)])

        def __call__(self, mem, mask, key, count=1, target=None, noise=None, x=None):
            n = len(mem)
            h = self.read2(self.read1(j.broadcast_to(self.slots, (n, 8, 32)), mem, mask), mem, mask)
            pred = self.net(h.reshape(n, -1))
            return pred[:, None] if target is None else j.square(pred - target).mean()
    return BigPoint()


def build(g, ag, arm):
    """Apply the arm's changes to a freshly made Matched agent."""
    full, arm = arm, arm.split("@")[0]
    if "@" in full:
        from own_train import knobs
        if knobs(full)["a"]:
            ag.est = big_point(g.d)
    if arm.startswith("Joint"):
        from prefix_run import archive
        return joint(g, ag, (g.schema if hasattr(g, "schema") else archive(g)[:2])[1].shape[-1],
                     arm[5] if arm[5] in "ZB" and arm[6:] in ("Point", "FM") else "")
    if "VB" in arm or arm.startswith("VariBAD"):
        from prefix_run import archive
        x, q = g.schema if hasattr(g, "schema") else archive(g)[:2]
        tok, cut = x.shape[-1], q.shape[-1] + g.a
        assert 0 < cut < tok, (tok, cut)
        if arm.startswith("VariBAD"):
            varibad(g, ag, tok, cut)
        else:
            return hybrid(g, ag, tok, cut, not arm.endswith("Z"))
    if arm.endswith("Z"):
        blind(ag)
    if arm.startswith(("PointNoise", "FMFix")):
        control(ag, arm)


def main(i, s, arm):
    import jax
    assert os.environ.get("OWN_SMOKE") or (jax.default_backend() == "gpu" and len(jax.devices()) == 1)
    from common import write
    from parity_run import Matched, train
    from parity_spec import REACH, digest, evaluation_seed, plan_for, splits
    assert str(OUT.resolve()).find("icrl-bench/") < 0, "outputs must stay outside the benchmark checkout"
    if i == 177:
        from official_env import Alchemy
        g = Alchemy(s)
        g.schema = (np.empty((0, 83)), np.empty((0, 41)))
    else:
        from parity_world import make
        g = make(i, s)
    ag = Matched(g, ARMS[arm])
    build(g, ag, arm)
    folder = OUT / f"models/E{i}/s{s}/{arm}"
    folder.mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(exist_ok=True)
    order = SimpleNamespace(folder=folder, protocol=plan_for(i), replay=False, inputs=folder, full=False,
                            cache_online=False, check=lambda: None)
    # The trainer goes online only for the name "ASTEROID"; the agent passed in decides the model.
    if "@" in arm:
        import own_train
        assert ARMS[arm] in ("Point", "ASTEROID") or not own_train.knobs(arm)["a"]
        params = own_train.train(g, i, s, ag, order, own_train.knobs(arm))
    else:
        params = train(g, i, s, "ASTEROID", ag, order)
    roll = g.make_roll(ag, False)
    es = evaluation_seed(i)
    for sp in splits(i):
        path = OUT / f"raw/E{i}-{s}-{arm}-{sp}.npz"
        if path.exists():
            continue
        tic = time.monotonic()
        batch = min(g.n, 16 if g.k * g.h > 8000 else 64 if g.k * g.h > 2500 else 128)
        blocks = [roll(params, sp, np.arange(u, min(u + batch, g.n)), g.k, 0, es + u) for u in range(0, g.n, batch)]
        r, c, y, length = (np.concatenate(x) for x in zip(*blocks))
        assert r.shape == (g.n, g.k) and np.isfinite(r).all() and np.isfinite(c).all()
        data = {}
        if g.e in (80, 81):
            data.update(cost=c, budget=g.sets[sp].get("budget", np.zeros(g.n)))
        if i in REACH:
            data.update(progress=g.env[sp].progress)
        write(path, seed=s, method=arm, base=ARMS[arm], eval_seed=es, split=sp, protocol=digest(plan_for(i)), reward=r,
              success=y, length=length, seconds=time.monotonic() - tic, **data)
        print("saved", path.name, round(float(r.sum(-1).mean()), 4), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
