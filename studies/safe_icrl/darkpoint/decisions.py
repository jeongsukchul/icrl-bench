"""Pure decision rules. No access to agents, GPUs, schedulers, or reported summaries."""
from dataclasses import dataclass
import numpy as np

YES = "Supported"
NO = "Rejected within tested conditions"
WAIT = "Inconclusive"
MIX = "Confounded"
TODO = "Untested"


@dataclass(frozen=True)
class Contrast:
    delta: np.ndarray  # training seed x metric (R,C,V_pp)
    low: np.ndarray
    high: np.ndarray

    @property
    def avg(self):
        return self.delta.mean(axis=0)


def compare(a, b, weights):
    """Average training seeds on each task before a paired task bootstrap."""
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3 or a.shape[1] != weights.shape[1]:
        raise ValueError("Unpaired or incomplete contrast")
    d = a.astype(float) - b
    if not np.isfinite(d).all():
        raise ValueError("Non-finite contrast")
    low, high = np.quantile(weights @ d.mean(0), [.025, .975], axis=0)
    return Contrast(d.mean(1), low, high)


def episode_risk(d):
    if (d.delta[:, 2] > 5).sum() >= 4 and d.low[2] > 0:
        return YES
    return NO if d.high[2] < 5 else WAIT


def adaptation(d):
    r, c, _ = d.avg
    if (d.delta[:, 2] > 0).sum() >= 2 or r < -.5:
        return NO
    if (d.delta[:, 2] < 0).all() and d.high[2] < 0 and r >= -.5 and c <= 0:
        return YES
    return WAIT


def estimator(d, identity):
    """Return OOD result separately from eligibility for recommendation."""
    r, c, v = d.avg
    good = r >= .5 and c <= 0 and v <= 0 and (d.delta[:, 0] > 0).sum() >= 4
    bad = d.high[0] < .5 or (d.delta[:, 1:] > 0).all(axis=1).sum() >= 4
    guard = identity.avg[0] > -.5 and identity.avg[2] <= 1
    return (WAIT if good == bad else YES if good else NO), bool(guard)


def transfer(d, identity):
    if d is None or identity is None or len(d.delta) != 3 or len(identity.delta) != 3:
        return WAIT, "before both splits of the 6 Students are complete"
    r = d.avg[0]
    if (r >= 1 and identity.avg[0] >= -.5 and max(d.avg[2], identity.avg[2]) <= 1
            and (d.delta[:, 0] > 0).all()):
        return YES, "review expanding to 45·46"
    if abs(r) < .5 or (d.delta[:, 0].min() < 0 < d.delta[:, 0].max()):
        return NO, "stop the existing transfer claim"
    return WAIT, "review 2 more seeds"


def energy_rule(seed_by_source, lo, hi):
    """Differences below zero favour the first estimator."""
    if seed_by_source.shape != (5, 4):
        return WAIT
    rows, cols = seed_by_source.mean(1), seed_by_source.mean(0)
    if hi < 0 and (rows < 0).sum() >= 4 and (cols < 0).sum() >= 3:
        return YES
    if lo > 0 and (rows > 0).sum() >= 4 and (cols > 0).sum() >= 3:
        return NO
    return WAIT
