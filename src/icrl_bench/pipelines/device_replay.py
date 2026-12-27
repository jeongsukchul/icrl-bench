"""Build replay directly on the rollout device. Disk writes finish before checkpoint commit."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.learners.scared import model
from icrl_bench.pipelines.crax_posterior import scared_frame


@partial(jax.jit, static_argnames=("action_size", "use_evidence"))
def _rows(result, budgets, action_size, use_evidence):
    events = result.trace.events
    valid = events.valid[:-1].T
    frames = result.trace.frames.swapaxes(0, 1)
    if use_evidence:
        frames = scared_frame(frames, result.trace.evidence.swapaxes(0, 1), action_size)
    state_valid = jnp.pad(valid, ((0, 0), (1, 0))) | jnp.pad(valid, ((0, 0), (0, 1)))
    features = jnp.where(state_valid[..., None], frames, model.PAD)
    actions = jnp.where(valid[..., None], events.action[:-1].swapaxes(0, 1), model.PAD)
    rows = dict(
        features=features.at[:, 1:, -action_size:].set(actions),
        reward=events.reward[:-1].T,
        cost=events.cost[:-1].T,
        reset=events.ended[:-1].T,
        terminal=events.trial_done[:-1].T & valid,
        valid=valid,
        budget=budgets,
        context=result.batch.context.swapaxes(0, 1),
    )
    return rows, valid.sum(1), jnp.any(valid[:, 1:] & ~valid[:, :-1])


def replay_rows(result, budgets, action_size, use_evidence=True):
    rows, lengths, gap = _rows(result, budgets, action_size, use_evidence)
    lengths, gap = jax.device_get((lengths, gap))
    kept = np.count_nonzero(lengths)
    if gap or not np.all(lengths[:kept]):
        raise ValueError("Non-prefix device replay")
    if kept < len(lengths):
        rows = jax.tree.map(lambda x: x[:kept], rows)
    return rows, lengths[:kept]


class Writes:
    """One bounded round of atomic replay writes. Re-raise worker errors on the training thread."""

    def __init__(self, save, overlap):
        self.save = save
        self.worker = ThreadPoolExecutor(max_workers=1) if overlap else None
        self.pending = []

    def __enter__(self):
        return self

    def submit(self, path, rows):
        if self.worker is None:
            self.save(path, jax.device_get(rows))
        else:
            jax.copy_to_host_async(rows)
            self.pending.append(self.worker.submit(self._write, path, rows))

    def _write(self, path, rows):
        self.save(path, jax.device_get(rows))

    def __exit__(self, exc_type, exc, tb):
        if self.worker is not None:
            self.worker.shutdown(wait=True)
            for writer in self.pending:
                writer.result()
