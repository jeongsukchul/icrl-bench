"""Trajectory-stratified, observed-collision supervision; no critic bootstrap labels."""

import json

import numpy as np

from icrl_bench.artifacts import atomic, sha


def stratified_world_split(ids, positive, seed=171800, minimum=4):
    unique, inverse = np.unique(ids, return_inverse=True)
    collision = np.zeros(len(unique), bool)
    np.logical_or.at(collision, inverse, positive)
    rng = np.random.default_rng(seed)
    selected = []
    for mask in [collision, ~collision]:
        group = unique[mask]
        if len(group) < 2 * minimum:
            raise ValueError(
                f"Need at least {2 * minimum} trajectories in each collision stratum; got {len(group)}"
            )
        count = min(len(group) - minimum, max(minimum, round(len(group) * 0.25)))
        selected.extend(rng.choice(group, count, replace=False))
    return np.isin(ids, selected)


def build(store, *, seeds=None):
    root = store.root
    marker = root / "reports/observed_dataset.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        for name, expected in saved["files"].items():
            if sha(root / "data" / name) != expected:
                raise RuntimeError("Frozen dataset changed: " + name)
        return saved["splits"]
    names = [
        "critic_train.npz",
        "critic_validation.npz",
        "posterior_train.npz",
        "posterior_validation.npz",
        "posterior_normalization.npz",
    ]
    if any((root / "data" / name).exists() for name in names):
        raise RuntimeError(
            "Partial dataset exists; preserve it and inspect the failed build before rebuilding"
        )
    chunks, provenance, old_audit = [], [], []
    for folder in sorted((root / "data").glob("ID_seed*")):
        if not (folder / "result.json").exists():
            continue
        receipt = json.loads((folder / "result.json").read_text())
        assert receipt["completed"] and not receipt["discarded_CPU_fixture"]
        assert receipt["truncated_episodes"] == 0, (
            "Censored collections require an outcome-independent censoring design"
        )
        with np.load(folder / "samples.npz") as f:
            a = {k: f[k] for k in f.files}
        a["trajectory"] = np.asarray([f"{folder.name}:world{slot}" for slot in a["world_slot"]])
        a["seed"] = np.full(len(a["target"]), receipt["seed"], np.int32)
        a["horizon"] = receipt["requested_horizon"]
        old_audit.append(
            dict(
                name=folder.name,
                observed_collision_rows_in_original_validation=int(
                    ((a["observed_return"] > 0) & a["validation"]).sum()
                ),
                collision_trajectories=int(len(np.unique(a["trajectory"][a["observed_return"] > 0]))),
            )
        )
        chunks.append(a)
        provenance.append(dict(folder=folder.name, samples_sha256=sha(folder / "samples.npz")))
    if not chunks:
        raise ValueError("Collect ID trajectories before building a dataset")
    if seeds is not None and {p["folder"] for p in provenance} != {f"ID_seed{i}" for i in seeds}:
        raise RuntimeError("All requested collection seeds must finish before freezing the split")
    ids = np.concatenate([c["trajectory"] for c in chunks])
    positive = np.concatenate([c["observed_return"] > 0 for c in chunks])
    validation = stratified_world_split(ids, positive)
    cursor = 0
    critic, posterior = {"train": [], "validation": []}, {"train": [], "validation": []}
    summary = {}
    for c in chunks:
        mask = validation[cursor : cursor + len(c["target"])]
        cursor += len(c["target"])
        # Short survivor tails are not negative labels. A collision is terminal
        # and fully observed even when fewer than1,024actions precede it.
        observed = ~c["censored"] & (c["sampled_time"] + 1024 <= c["horizon"])
        for role, select in [("train", ~mask), ("validation", mask)]:
            keep = select & observed
            critic[role].append(
                dict(
                    features=c["features"][keep],
                    target=c["observed_return"][keep].astype(np.float32),
                    trajectory=c["trajectory"][keep],
                    sampled_time=c["sampled_time"][keep],
                )
            )
            if "theta" in c:
                x = c["features"][select]
                posterior[role].append(
                    dict(
                        current=x[:, :98],
                        history=x[:, 108:].reshape(-1, 50, 18),
                        theta=c["theta"][select],
                        world_slot=c["world_slot"][select],
                        trajectory_seed=c["seed"][select],
                        trajectory=c["trajectory"][select],
                    )
                )
    for role in ["train", "validation"]:
        values = {k: np.concatenate([c[k] for c in critic[role]]) for k in critic[role][0]}
        y = values["target"]
        assert ((y >= 0) & (y <= 1)).all()
        positive_ids = np.unique(values["trajectory"][y > 0])
        assert len(positive_ids) >= 4
        np.savez_compressed(root / "data" / f"critic_{role}.npz", **values)
        flow = {k: np.concatenate([c[k] for c in posterior[role]]) for k in posterior[role][0]}
        assert np.isfinite(flow["theta"]).all() and np.abs(flow["theta"]).max() <= 1 + 1e-5
        np.savez_compressed(root / "data" / f"posterior_{role}.npz", **flow)
        summary[role] = dict(
            rows=len(y),
            positive_rows=int((y > 0).sum()),
            positive_trajectories=len(positive_ids),
            trajectories=len(np.unique(values["trajectory"])),
            posterior_rows=len(flow["theta"]),
            binary_prevalence=float((y > 0).mean()),
        )
        if role == "train":
            features = np.concatenate([flow["history"].reshape(-1, 900), flow["current"]], -1)
            mean = features.mean(0, dtype=np.float64).astype(np.float32)
            scale = np.maximum(features.std(0, dtype=np.float64), 0.01).astype(np.float32)
            np.savez_compressed(root / "data/posterior_normalization.npz", mean=mean, scale=scale)
            train_ids = set(values["trajectory"])
        else:
            assert not train_ids & set(values["trajectory"])
    atomic(
        root / "reports/observed_dataset.json",
        dict(
            completed=True,
            source=provenance,
            splits=summary,
            seed=171800,
            whole_trajectory_split=True,
            collision_stratified=True,
            bootstrapped_targets_used=False,
            target="Actual up-to1024-step gamma0.9999 collision return, fully observed windows or collision terminals only",
            original_split_audit=old_audit,
            files={p.name: sha(p) for p in (root / "data").glob("critic_*.npz")}
            | {p.name: sha(p) for p in (root / "data").glob("posterior_*.npz")},
        ),
    )
    return summary
