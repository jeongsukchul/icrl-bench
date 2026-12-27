"""Offline PCA and frozen Teacher sensitivity. Input: preparation directory."""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.context.estimators.controlled import layouts
from icrl_bench.artifacts import restored, sha
from icrl_bench.context import native_latent_teacher as teacher


def audit(root):
    archive = root / "archive"
    policy = root / "teacher" / "policy.msgpack"
    fit = json.loads((root / "teacher" / "fit.json").read_text())
    assert sha(policy) == fit["sha256"] == json.loads((archive / "config.json").read_text())["teacher_sha256"]
    params = restored(policy)
    cfg = teacher.TaskSettings(**fit["settings"])
    data = np.load(archive / "data.npz")
    z = data["z"].astype(float)
    raw = data["layout"].reshape(len(z), -1) / 1.5
    np.testing.assert_allclose(teacher.encode_context(params, jnp.array(raw), cfg), z, atol=2e-5)
    split = json.loads((archive / "split.json").read_text())
    print({k: len(v) for k, v in split.items()})
    train = z[split["train"]]
    center = train.mean(0)
    _, _, vt = np.linalg.svd(train - center, full_matrices=False)
    valid, frames = data["valid"], data["frames"]

    @jax.jit
    def predict(x, code):
        mu, logstd = teacher.action_from_code(params, x, code, cfg)
        _, vc = teacher.values_from_code(params, x, code, cfg)
        return jnp.tanh(mu), mu, logstd, vc

    for name in ("val", "test"):
        idx = np.asarray(split[name])
        assert not set(idx).intersection(split["train"])
        i, t = np.nonzero(valid[idx])
        x = frames[idx[i], t, :cfg.public_size]
        truth = z[idx]
        a, m, l, v = predict(x, truth[i].astype('f'))
        print(name, len(i), "frames. d, retained %, action RMSE, KL, cost V RMSE")
        for d in (1, 2, 4, 6, 8, 12, 16, 24, 32):
            recon = center + (truth - center) @ vt[:d].T @ vt[:d]
            retained = 1 - np.sum((truth-recon)**2) / np.sum((truth-center)**2)
            b, n, s, w = predict(x, recon[i].astype('f'))
            kl = (s-l + .5*(jnp.exp(2*l-2*s) + (m-n)**2 * jnp.exp(-2*s)-1)).sum(-1).mean()
            print(f"{d} {100*retained:.4f} {jnp.mean((a-b)**2)**.5:.6f} {kl:.6f} {jnp.mean((v-w)**2)**.5:.6f}")


    # Controlled catalogue varies only in goal. Probe new ID/OOD pairs, all four signs.
    study = json.loads(Path("runs/darkpoint_decision/matched/config.json").read_text())
    assert study["teacher_sha256"] == fit["sha256"]
    rng = np.random.default_rng(20261214)

    def codes(bounds):
        xy = rng.uniform(*bounds, (256, 2))
        context = layouts(xy, study["cfg"]["hazards"]).reshape(-1, 18) / 1.5
        return np.asarray(teacher.encode_context(params, jnp.array(context), cfg), dtype=float)

    train = codes(study["cfg"]["train_range"])
    center = train.mean(0)
    _, _, vt = np.linalg.svd(train - center, full_matrices=False)
    for key in ["train_range", "ood_range"]:
        test = codes(study["cfg"][key]) - center
        print("controlled", key, "d, retained %")
        for d in (2, 4, 8, 16):
            print(d, round(100 * np.sum((test @ vt[:d].T)**2) / np.sum(test**2), 4))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
