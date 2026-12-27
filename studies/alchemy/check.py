"""Reconstruct public histories, rule sets and rewards without using policy code."""

import hashlib
import os
from pathlib import Path
import json
import numpy as np

ROOT = Path(os.environ["ROOT"])
NAMES = ["full_point", "full_gaussian", "full_fm", "axis_point", "axis_gaussian", "axis_fm"]
MODES = ["ppo", "bc", "fixed5", "resolved", "swap5", "resample", "exchange", "prior", "oracle"]
LEVELS = [8, 48]
SEEDS = [42, 43, 44]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate():
    table = ROOT.parent / "alchemy_p9_1216" / "control.npz"
    ref = np.load(table)
    rule = np.arange(48)
    axis_action = (ref["r"] == 15).astype(np.int32)
    counts = ref["mask"].sum(-1)
    unique = (np.einsum("hm,mac->hac", ref["mask"].astype(np.int32), axis_action) > 0).sum(-1) == 1
    axes = None
    tests = {"control": sha(table), "seeds": {}, "code": {}}
    for p in Path(__file__).parent.glob("*.py"):
        tests["code"][p.name] = sha(p)
    for s in SEEDS:
        path = ROOT / "out" / str(s)
        with np.load(path / "eval.npz") as z:
            assert list(z["methods"]) == NAMES and list(z["modes"]) == MODES and list(z["levels"]) == LEVELS
            assert int(z["eval_seed"]) == 2026122011 and int(z["seed"]) == s
            if axes is None:
                axes = z["axes"]
            np.testing.assert_array_equal(axes, z["axes"])
            np.testing.assert_array_equal(np.sort(axes[0]), np.sort(axes[1]))
            a, rew, out, pre, post, known = [
                z[k] for k in ("action", "reward", "outcome", "before", "after", "resolved")
            ]
            assert a.shape == (9, 6, 2, 2, 32, 48, 10) and np.all((a >= 0) & (a < 6))
            state = np.broadcast_to(ref["init"][3:, None, :], a.shape[:-1])
            for k in range(10):
                axis = axes[:, None, :, None, k]
                act = a[..., k]
                np.testing.assert_array_equal(pre[..., k], counts[state])
                np.testing.assert_array_equal(known[..., k], unique[state, axis])
                np.testing.assert_array_equal(rew[..., k], ref["r"][rule, axis, act])
                obs = ref["t"][rule, axis, act]
                np.testing.assert_array_equal(out[..., k], obs)
                state = ref["nxt"][state, axis, act, obs]
                assert np.all(state >= 0) and np.all(ref["mask"][state, rule])
                np.testing.assert_array_equal(post[..., k], counts[state])
            for mode in [2, 4]:
                np.testing.assert_array_equal(a[mode, ..., :5], a[0, ..., :5])
            for mode in [2, 3, 4, 5]:
                np.testing.assert_array_equal(a[mode, ::3], a[0, ::3])
            np.testing.assert_array_equal(a[0, :, :, :, :, :, 0], a[7, :, :, :, :, :, 0])
            # Same clue, axis, particles and Gumbel must give same first action.
            for l, n in enumerate(LEVELS):
                for m in [0, 1, 2, 3, 4, 5, 7]:
                    f = a[m, :, :, l, :, :, 0].reshape(6, 2, 32, 48 // n, n)
                    assert (f == f[..., :1]).all()
        logs = [json.loads(line) for line in (path / "train.jsonl").read_text().splitlines()]
        assert (
            len(logs) == 200
            and logs[-1]["decisions"] == 1024000
            and np.isfinite([r["loss"] for r in logs]).all()
        )
        teacher = np.load(path / "teacher.npz")
        assert (teacher["logits"].argmax(-1) == ref["r"].argmax(-1).ravel()).all()
        assert np.load(path / "loss.npy").shape == (2, 4000, 3)
        tests["seeds"][str(s)] = {p.name: sha(p) for p in path.iterdir() if p.is_file()}
        print(s, "checked", a.size, "trials")
    (ROOT / "reports/verified.json").write_text(json.dumps(tests, indent=2))


if __name__ == "__main__":
    validate()
